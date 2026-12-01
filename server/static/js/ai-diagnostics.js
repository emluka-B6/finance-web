(() => {
    const workspace = document.getElementById('diagnostics-workspace');
    const feedback = document.getElementById('diagnostics-feedback');
    const errorMessage = 'Could not refresh the diagnostics. Reload the page before trying again.';
    let pending = false;

    async function update(url, options, focusRow) {
        if (pending) return;
        pending = true;
        const error = workspace.querySelector('#diagnostics-error');
        if (error) error.hidden = true;
        feedback.textContent = '';
        workspace.setAttribute('aria-busy', 'true');
        try {
            const response = await fetch(url, options);
            if (!response.ok) throw new Error('Request failed');
            const page = new DOMParser().parseFromString(await response.text(), 'text/html');
            const replacement = page.getElementById(workspace.id);
            if (!replacement) throw new Error('Unexpected response');

            const scrollY = window.scrollY;
            workspace.replaceChildren(...replacement.childNodes);
            history.replaceState(history.state, '', response.url);
            const selected = workspace.querySelector('[data-diagnostics-entry][aria-current]');
            if (focusRow) (selected || workspace.querySelector('#execution-details'))?.focus({ preventScroll: true });
            window.scrollTo({ top: scrollY, behavior: 'instant' });
            feedback.textContent = workspace.querySelector('#execution-details .alert')?.textContent.trim()
                || 'Execution details updated.';
        } catch {
            const error = workspace.querySelector('#diagnostics-error');
            if (error) {
                error.hidden = false;
                error.textContent = errorMessage;
                error.scrollIntoView({ block: 'nearest', inline: 'nearest' });
            } else {
                feedback.textContent = errorMessage;
            }
        } finally {
            pending = false;
            workspace.removeAttribute('aria-busy');
        }
    }

    workspace.addEventListener('click', (event) => {
        const link = event.target.closest('[data-diagnostics-entry]');
        if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        update(link.href, {}, event.detail === 0);
    });

    workspace.addEventListener('submit', (event) => {
        if (!event.submitter) return;
        event.preventDefault();
        const body = new FormData(event.target);
        body.set(event.submitter.name, event.submitter.value);
        // The review buttons named "action" shadow the form's action property.
        update(event.target.getAttribute('action'), { method: 'POST', body }, true);
    });
})();