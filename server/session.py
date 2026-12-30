from datetime import datetime, timedelta
from collections import Counter

import pytz
from pathlib import Path
from secrets import token_hex

from flask import Blueprint, abort, flash, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required
from sqlalchemy import func

from misc.extensions import db  # your global SQLAlchemy instance
from . import wig20
from .equity_market_drivers import load_equity_market_drivers, remove_sentiment_execution, remove_sentiment_executions, sentiment_execution_key
from .diagnostics import VALID_BY_DEFAULT, answer_chunks, diagnostics_lock, execution_status, read_records, record_key, search_hosts, write_records


class ActivityLog(db.Model):
    # this bind key causes troubles in tests, becuase in tests the session is in filesystem
    # alterantivly move ActivityLog to models/activitylog.py and remove binding (entirely ?)
    
    __bind_key__ = "sessions"        # 👈 use the same database as Flask-Session
    __tablename__ = "activity_logs"  # your custom table name

    id = db.Column(db.Integer, primary_key=True)
    user = db.Column(db.String(80))
    route = db.Column(db.String(120))
    method = db.Column(db.String(10))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<ActivityLog {self.user} {self.route} {self.method}>"
    

def log_activity(path: str, method: str) -> None:
    """Logs user route visits and actions."""
    try:
        user_name = current_user.name if current_user.is_authenticated else "guest"
        new_log = ActivityLog(
            user=user_name, route=path, method=method, timestamp=datetime.utcnow(), # type: ignore
        )
        db.session.add(new_log)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"[ActivityLog Error] {e}")


def clean_old_logs(days):
    cutoff = datetime.utcnow() - timedelta(days=days)
    deleted = ActivityLog.query.filter(ActivityLog.timestamp < cutoff).delete()
    db.session.commit()
    print(f"🧹 Deleted {deleted} old log entries older than {days} days.")     
    
#show on the bar chart hours activity of the last 30 days
#below in the table most frequently viewed route or next to the chart ?
#or two tables one overall and one for current user

stats_bp = Blueprint("stats", __name__)


@stats_bp.route('/ai-diagnostics', methods=['GET', 'POST'])
@login_required
def ai_diagnostics():
    if not current_user.is_admin():
        abort(403)
    token = session.setdefault('diagnostics_csrf', token_hex(32))
    path = Path(wig20.DIAGNOSTICS_LOG_FILE)
    try:
        if request.method == 'GET':
            with diagnostics_lock(path):
                entries = _index_diagnostics_records(read_records(path))
        else:
            if request.form.get('csrf_token') != token:
                abort(403)
            action = request.form.get('action')
            if action == 'remove-selected':
                return _remove_selected_executions(path, request.form.getlist('entries'))
            key = request.form.get('entry', '')
            if key.startswith('sentiment-'):
                return _review_sentiment_execution(key, action)
            return _review_wig_execution(path, key, action)
    except (OSError, ValueError):
        return render_template('ai_diagnostics.html', log_error=True), 503

    return _render_diagnostics(entries, request.args.get('entry'), token)


def _index_diagnostics_records(records):
    return {record_key(index, record): (index, record) for index, record in enumerate(records)}


def _remove_wig_executions(path, keys):
    with diagnostics_lock(path):
        records = read_records(path)
        remaining = [record for index, record in enumerate(records)
                     if record_key(index, record) not in keys]
        removed = len(records) - len(remaining)
        if removed:
            write_records(path, remaining)
        return removed


def _remove_selected_executions(path, entries):
    keys = set(entries)
    if not keys or '' in keys:
        abort(400)
    sentiment_keys = {key for key in keys if key.startswith('sentiment-')}
    wig_keys = keys - sentiment_keys
    removed = 0
    try:
        if wig_keys:
            removed = _remove_wig_executions(path, wig_keys)
        if sentiment_keys:
            removed += remove_sentiment_executions(sentiment_keys)
    except (OSError, ValueError):
        flash(f'Removed {removed} of {len(keys)} selected executions. The removal could not be completed.', 'danger')
    else:
        skipped = len(keys) - removed
        message = f'Removed {removed} of {len(keys)} selected executions.'
        if skipped:
            message += ' The remaining selections had changed or were already removed.'
        flash(message, 'warning' if skipped else 'success')
    return redirect(url_for('stats.ai_diagnostics'), code=303)


def _review_sentiment_execution(key, action):
    if action != 'remove':
        abort(400)
    if remove_sentiment_execution(key):
        flash('Execution removed.', 'success')
    else:
        flash('This execution changed. Select it again to review it.', 'warning')
    return redirect(url_for('stats.ai_diagnostics'), code=303)


def _review_wig_execution(path, key, action):
    with diagnostics_lock(path):
        records = read_records(path)
        entries = _index_diagnostics_records(records)
        if action not in ('validate', 'remove'):
            abort(400)
        if key not in entries:
            flash('This execution changed. Select it again to review it.', 'warning')
            return redirect(url_for('stats.ai_diagnostics'), code=303)
        index, record = entries[key]
        if action == 'validate':
            if execution_status(record)[0] != 'Unrevised':
                abort(409)
            record['validated'] = True
            key = record_key(index, record)
        else:
            records.pop(index)
            if records:
                neighbor = max(index - 1, 0)
                key = record_key(neighbor, records[neighbor])
            else:
                key = None
        write_records(path, records)
        flash('Execution validated.' if action == 'validate' else 'Execution removed.', 'success')
        return redirect(url_for('stats.ai_diagnostics', entry=key), code=303)


def _render_diagnostics(entries, selected, token):
    sentiment_entries = {
        sentiment_execution_key(i, item): item
        for i, item in enumerate(load_equity_market_drivers().get('executions', []))
    }
    executions = [(key, item) for key, (_, item) in reversed(entries.items())]
    executions.extend(sentiment_entries.items())
    executions.sort(key=lambda row: row[1].get('requested_at') or '', reverse=True)
    if selected not in entries and selected not in sentiment_entries:
        selected = executions[0][0] if executions else None
    record = entries[selected][1] if selected in entries else None
    sentiment = sentiment_entries.get(selected)
    return render_template('ai_diagnostics.html', executions=executions,
                           selected=selected, record=record, hosts=search_hosts(record or sentiment or {}),
                           sentiment_entries=sentiment_entries, sentiment=sentiment,
                           csrf_token=token, execution_status=execution_status, answer_chunks=answer_chunks,
                           valid_by_default=VALID_BY_DEFAULT)


def get_hours_map(cutoff):
    # Group by HOUR of the day (0–23)
    hourly_counts = (
        db.session.query(func.extract('hour', ActivityLog.timestamp).label('hour'),
                         func.count(ActivityLog.id).label("count"))
        .filter(ActivityLog.timestamp >= cutoff)
        .group_by('hour')
        .order_by('hour')
        .all()
    )
    # hourly_counts like [('00', 12), ('03', 5), ('13', 42), ...]
    # local offset in hours (example: +1 for Warsaw, +2 for DST)
    local_offset = int((datetime.now() - datetime.utcnow()).total_seconds() // 3600)

    # map {hour_utc: count}
    hour_map = {}
    for row in hourly_counts:
        hour_value = row[0]
        count_value = row[1]
        if hour_value is None:
            continue
        hour_map[(int(hour_value) + local_offset) % 24] = int(count_value)
    return hour_map
    
def get_hours_map_with_dst(cutoff):    
    # get timestamps (as Python datetimes) for last 30 days
    rows = (
        db.session.query(ActivityLog.timestamp)
        .filter(ActivityLog.timestamp >= cutoff)
        .all()
    )
    # rows is list of (timestamp,) tuples

    # choose timezone for display/aggregation (UTC or local)
    local_tz = pytz.timezone("Europe/Warsaw")

    hour_map = Counter()
    for (ts,) in rows:
        # ensure tz-aware and convert to desired zone
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=pytz.UTC)
        local_ts = ts.astimezone(local_tz)
        hour_map[local_ts.hour] += 1
  
    return hour_map

WITH_DST_PRECISE = True

@stats_bp.route('/activity')
@login_required
def activity():
    cutoff = datetime.utcnow() - timedelta(days=30)
    # map {hour_local_time: count}
    hour_map = get_hours_map_with_dst(cutoff) if WITH_DST_PRECISE else get_hours_map(cutoff)

    # convert hours 0–23 with offset wrap-around
    hours = [f"{h:02d}" for h in range(24)]
    counts = [hour_map.get(h, 0) for h in range(24)]

    # Top routes overall
    top_routes_overall = (
        db.session.query(ActivityLog.route, func.count(ActivityLog.id))
        .group_by(ActivityLog.route)
        .order_by(func.count(ActivityLog.id).desc())
        .limit(10)
        .all()
    )

    # Top routes for current user
    top_routes_user = (
        db.session.query(ActivityLog.route, func.count(ActivityLog.id))
        .filter(ActivityLog.user == current_user.name)
        .group_by(ActivityLog.route)
        .order_by(func.count(ActivityLog.id).desc())
        .limit(10)
        .all()
    )

    return render_template(
        "stats.html",
        hours=hours,
        counts=counts,
        top_routes_overall=top_routes_overall,
        top_routes_user=top_routes_user
    )
