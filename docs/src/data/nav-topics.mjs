// The documentation structure: five topics, shown as tabs in the header, each with its own sidebar.
//
// Principles:
//   - five topics, one per kind of reader need (roughly Diátaxis): learn, do, look up, see, join
//   - each topic gets its own sidebar, so no one sees the whole tree at once
//   - at most two levels inside a topic; short, sentence-case labels
//   - no "Overview" pages: a section's intro is the lead of its first page
//   - ONE home for examples (a gallery), instead of worked examples + tutorials + workshops
//
// Only the navigation moves here; page URLs still follow the old folders. A real migration
// would move the files to match (and add redirects).

const page = (label, slug) => ({ label, slug });

export const topics = [
	{
		label: 'Get started',
		icon: 'rocket',
		link: '/getting-started/quickstart/',
		items: [
			page('Quickstart', 'getting-started/quickstart'),
			{
				label: 'Install',
				items: [
					page('1. Set up an environment', 'getting-started/installation-instructions/1-set-up-virtual-environment'),
					page('2. Install MapReader', 'getting-started/installation-instructions/2-install-mapreader'),
					page('3. Use it in notebooks', 'getting-started/installation-instructions/3-add-virtual-environment-to-notebooks'),
				],
			},
			{
				label: 'Coding basics',
				collapsed: true,
				items: [
					page('Using the terminal', 'in-depth-resources/coding-basics/terminal'),
					page('Python packages', 'in-depth-resources/coding-basics/python-packages'),
					page('Virtual environments', 'in-depth-resources/coding-basics/virtual-environments'),
					page('Jupyter notebooks', 'in-depth-resources/coding-basics/jupyter-notebooks'),
					page('GitHub basics', 'in-depth-resources/github-basics'),
				],
			},
		],
	},
	{
		label: 'Guides',
		icon: 'open-book',
		link: '/introduction/what-is-mapreader/',
		items: [
			page('How MapReader works', 'introduction/what-is-mapreader'),
			{
				label: 'Prepare your data',
				items: [
					page('Choosing maps and files', 'using-mapreader/input-guidance/file-map-options'),
					page('Using tile servers', 'using-mapreader/input-guidance/accessing-maps-via-tileservers'),
					page('Preparing metadata', 'using-mapreader/input-guidance/preparing-metadata'),
					page('Organising your folders', 'using-mapreader/input-guidance/recommended-directory-structure'),
				],
			},
			{
				label: 'Run the pipeline',
				items: [
					page('Download', 'using-mapreader/step-by-step-guide/1-download'),
					page('Load and patchify', 'using-mapreader/step-by-step-guide/2-load'),
					page('Annotate', 'using-mapreader/step-by-step-guide/3-annotate'),
					page('Train a classifier', 'using-mapreader/step-by-step-guide/4-classify/train'),
					page('Predict', 'using-mapreader/step-by-step-guide/4-classify/infer'),
					page('Post-process', 'using-mapreader/step-by-step-guide/5-post-process'),
					page('Spot text', 'using-mapreader/step-by-step-guide/6-spot-text'),
				],
			},
			{
				label: 'Concepts',
				items: [
					page('Choosing a patch size', 'concepts/patch-size'),
					page('Evaluating a model', 'concepts/evaluating-models'),
					page('Hardware', 'concepts/hardware'),
					page('Using it responsibly', 'concepts/responsible-use'),
					page('Glossary', 'concepts/glossary'),
				],
			},
			{
				label: 'Help',
				items: [
					page('Troubleshooting', 'getting-started/troubleshooting-problems'),
					page('FAQ', 'getting-started/faq'),
				],
			},
		],
	},
	{
		label: 'Examples',
		icon: 'map', // custom: see src/components/TopicIcon.astro
		link: '/examples/',
		// one page, no submenu: the page itself is filterable (see ExampleExplorer.astro).
		// Example pages that live in the docs (tutorials/*) are linked from the cards.
		items: [page('Examples', 'examples')],
	},
	{
		label: 'Reference',
		icon: 'seti:python',
		link: '/api/mapreader/',
		items: [
			{ label: 'API', items: [{ autogenerate: { directory: 'api', collapsed: true } }] },
			page('Models', 'reference/models'),
			page('Data', 'reference/data'),
			page('Changelog', 'reference/changelog'),
		],
	},
	{
		label: 'Community',
		icon: 'heart',
		link: '/community-and-contributions/joining-the-community/',
		items: [
			{
				label: 'About',
				items: [
					page('About MapReader', 'about'),
					page('How to cite', 'about/cite'),
					page('Research using MapReader', 'about/research-using-mapreader'),
				],
			},
			page('Join the community', 'community-and-contributions/joining-the-community'),
			page('Events', 'community-and-contributions/events'),
			page('Workshop materials', 'community-and-contributions/workshop-materials'),
			page('Share your story', 'community-and-contributions/share-your-story'),
			page('Code of conduct', 'community-and-contributions/code-of-conduct-and-inclusivity'),
			{
				label: 'Contribute',
				items: [
					page('How to contribute', 'community-and-contributions/contribution-guide/ways-of-working'),
					page('Add yourself as a contributor', 'community-and-contributions/contribution-guide/how-to-add-yourself-as-a-contributor'),
					page('Write an example', 'community-and-contributions/contribution-guide/getting-started-with-contributions/write-tutorial-or-worked-example'),
					page('Improve the docs', 'community-and-contributions/contribution-guide/getting-started-with-contributions/add-or-update-documentation'),
					page('Contribute code', 'community-and-contributions/contribution-guide/getting-started-with-contributions/add-or-update-code'),
				],
			},
			{
				label: 'Developer notes',
				collapsed: true,
				items: [
					page('Pre-commit hooks', 'community-and-contributions/contribution-guide/developers-corner/installing-using-precommit'),
					page('Running tests', 'community-and-contributions/contribution-guide/developers-corner/running-tests'),
					page('Version numbers', 'community-and-contributions/contribution-guide/developers-corner/managing-version-numbers'),
					page('Building the conda package', 'community-and-contributions/contribution-guide/developers-corner/building-conda-package'),
				],
			},
		],
	},
];

// Pages that render without a topic sidebar
export const unlisted = [
	'/', // splash home page
	'/index',
	'/tutorials/**', // example pages: reached from the Examples cards, shown without a menu
	'/examples/*', // rendered notebooks (scripts/gen_notebooks.py), likewise
];
