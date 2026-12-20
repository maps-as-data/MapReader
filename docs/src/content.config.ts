import { defineCollection } from 'astro:content';
import { file } from 'astro/loaders';
import { z } from 'astro/zod';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';
import { topicSchema } from 'starlight-sidebar-topics/schema';

export const collections = {
	docs: defineCollection({ loader: docsLoader(), schema: docsSchema({ extend: topicSchema }) }),
	// Text source for <Pipeline> diagrams
	pipelineStages: defineCollection({
		loader: file('src/data/pipeline-stages.yaml'),
		schema: z.object({
				guide: z.string().optional(),
			title: z.string(),
			optional: z.boolean().default(false),
			api: z.string(),
			items: z.array(z.string()),
		}),
	}),
	// Text source for <ExampleExplorer>
	examples: defineCollection({
		loader: file('src/data/examples.yaml'),
		schema: ({ image }) =>
			z.object({
				title: z.string(),
				summary: z.string(),
				kind: z.enum(['interactive', 'notebook', 'workshop']),
				// where it sits in the gallery: whole pipeline, one step, or outside the usual pipeline
				scope: z.enum(['pipeline', 'step', 'beyond']).optional(),
				// pipeline stage ids (src/data/pipeline-stages.yaml) the example covers or focuses on
				stages: z.array(z.string()).default([]),
				// for "beyond" examples: how it departs from the usual map pipeline
				departs: z.string().optional(),
				level: z.enum(['beginner', 'intermediate', 'advanced']).optional(),
				keywords: z.array(z.string()).default([]),
				notebook: z.string().optional(),
				gpu: z.string().optional(),
				variants: z.array(z.object({ label: z.string(), notebook: z.string() })).default([]),
				tags: z.array(z.string()).default([]),
				link: z.string(),
				image: image().optional(),
				date: z.string().optional(),
			}),
	}),
};
