import type { ModelOptionsResponse } from '@/types/youtab'

// Also reject old provider-qualified selections restored from a saved session.
export function isWorkRoute(id?: string | null) {
  return typeof id === 'string' && /(?:^|[/:])simorgh$/i.test(id.trim())
}

export function runtimeModels(options: ModelOptionsResponse): ModelOptionsResponse {
  if (!isWorkRoute(options.model) && !options.providers?.some(provider =>
    provider.models?.some(isWorkRoute) || provider.featured_models?.some(isWorkRoute))) return options
  return {
    ...options,
    ...(isWorkRoute(options.model) && { model: '', provider: '' }),
    providers: options.providers?.flatMap(provider => {
      const models = provider.models?.filter(model => !isWorkRoute(model))
      const featured = provider.featured_models?.filter(model => !isWorkRoute(model))
      if (provider.models?.length && !models?.length && !featured?.length) return []
      return [{ ...provider, models, featured_models: featured }]
    })
  }
}
