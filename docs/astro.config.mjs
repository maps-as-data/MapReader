// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import starlightSidebarTopics from 'starlight-sidebar-topics';
import { topics, unlisted } from './src/data/nav-topics.mjs';

/**
 * Hosted on Read the Docs, which builds every branch, tag and pull request on its own and
 * serves each one under its own path (/en/latest/, /en/v1.9.0/, ...). The build tells us
 * where it will be served through READTHEDOCS_CANONICAL_URL; locally the site is at /.
 * See https://docs.readthedocs.com/platform/stable/reference/environment-variables.html
 */
const canonical = process.env.READTHEDOCS_CANONICAL_URL
	? new URL(process.env.READTHEDOCS_CANONICAL_URL)
	: new URL('http://localhost:4321/');
const rtdVersion = process.env.READTHEDOCS_VERSION ?? 'latest';
const isPreview = process.env.READTHEDOCS_VERSION_TYPE === 'external'; // a pull request build

export default defineConfig({
	site: canonical.origin,
	base: canonical.pathname,
	trailingSlash: 'always',
	integrations: [
		starlight({
			title: 'MapReader',
			description: 'Open-source software for finding features and text across large collections of maps.',
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/maps-as-data/MapReader' }],
			// "Edit page" only where the page matches main
			editLink:
				rtdVersion === 'latest' ? { baseUrl: 'https://github.com/maps-as-data/MapReader/edit/main/docs/' } : undefined,
			head: [
				// Read the Docs Addons (search, version list, notifications) look for this
				{ tag: 'meta', attrs: { name: 'readthedocs-addons-api-version', content: '1' } },
				...(isPreview ? [{ tag: 'meta', attrs: { name: 'robots', content: 'noindex' } }] : []),
			],
			customCss: ['./src/styles/custom.css', './src/styles/calm-sidebar.css'],
			components: {
				Header: './src/components/overrides/Header.astro',
				Sidebar: './src/components/overrides/Sidebar.astro',
				ThemeSelect: './src/components/overrides/ThemeSelect.astro',
			},
			plugins: [starlightSidebarTopics(topics, { exclude: unlisted })],
		}),
	],
});
