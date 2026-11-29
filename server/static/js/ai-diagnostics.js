(() => {
    const workspace = document.getElementById('diagnostics-workspace');
    const feedback = document.getElementById('diagnostics-feedback');
    let pending = false;

    async function update(url, options, focusRow) {
        if (pending) return;
        pending = true;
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
            feedback.classList.add('visually-hidden');
            feedback.textContent = workspace.querySelector('#execution-details .alert')?.textContent.trim()
                || 'Execution details updated.';
        } catch {
            feedback.classList.remove('visually-hidden');
            feedback.textContent = 'Could not refresh the diagnostics. Reload the page before trying again.';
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
        update(event.target.action, { method: 'POST', body }, true);
    });
})();