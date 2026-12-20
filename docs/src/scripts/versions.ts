/**
 * Version picker, filled from Read the Docs.
 *
 * Read the Docs builds each version of the docs separately and, through its Addons script,
 * tells every page which versions exist by firing `readthedocs-addons-data-ready`.
 * We put a <select> into every [data-docs-version-slot] (the sidebar's lower-left dock, or the
 * floating one on pages without a sidebar). Outside Read the Docs (`npm run dev`) the event
 * never fires and the slots stay empty, which hides them.
 *
 * Read the Docs' own notifications (e.g. "you are reading an old version") come from the
 * same Addons script and are configured in the project's dashboard.
 * https://docs.readthedocs.com/platform/stable/addons.html
 */

interface RtdVersion {
	slug: string;
	verbose_name?: string;
	hidden?: boolean;
	urls: { documentation: string };
}

function pathAfter(base: string): string {
	const prefix = new URL(base, location.href).pathname;
	return location.pathname.startsWith(prefix) ? location.pathname.slice(prefix.length) : '';
}

// the same page in another version, or that version's home page if it doesn't have it
async function samePageIn(target: RtdVersion, current: RtdVersion): Promise<string> {
	const home = target.urls.documentation;
	const url = new URL(pathAfter(current.urls.documentation), home).href;
	try {
		if ((await fetch(url, { method: 'HEAD' })).ok) return url;
	} catch {}
	return home;
}

function picker(versions: RtdVersion[], current: RtdVersion): HTMLElement {
	const label = document.createElement('label');
	label.className = 'mr-version-select';
	label.innerHTML = '<span class="mr-version-label">Version</span>';
	const select = document.createElement('select');
	select.setAttribute('aria-label', 'Documentation version');
	for (const v of versions) select.append(new Option(v.verbose_name ?? v.slug, v.slug, false, v.slug === current.slug));
	select.addEventListener('change', async () => {
		const target = versions.find((v) => v.slug === select.value);
		if (target) location.href = await samePageIn(target, current);
	});
	label.append(select);
	return label;
}

document.addEventListener('readthedocs-addons-data-ready', (event) => {
	const data = (event as CustomEvent).detail?.data?.();
	const current: RtdVersion | undefined = data?.versions?.current;
	if (!current) return;
	const versions: RtdVersion[] = (data.versions.active ?? []).filter((v: RtdVersion) => !v.hidden);
	if (!versions.some((v) => v.slug === current.slug)) versions.unshift(current);
	document.querySelectorAll('[data-docs-version-slot]').forEach((slot) => {
		slot.replaceChildren(picker(versions, current));
	});
});
