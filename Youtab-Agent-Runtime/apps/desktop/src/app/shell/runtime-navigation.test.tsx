import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $simorghWorkOpen } from '@/store/work-surface'

import { RuntimeNavigation } from './runtime-navigation'

afterEach(cleanup)
beforeEach(() => $simorghWorkOpen.set(false))

describe('Runtime navigation', () => {
  it('opens Work without replacing a Runtime draft and returns to Runtime', () => {
    render(<MemoryRouter><RuntimeNavigation /><input aria-label="Runtime draft" defaultValue="draft" /></MemoryRouter>)
    const draft = screen.getByLabelText('Runtime draft')
    fireEvent.click(screen.getByRole('button', { name: 'Work' }))
    expect($simorghWorkOpen.get()).toBe(true)
    expect(screen.getByLabelText('Runtime draft')).toBe(draft)
    expect((draft as HTMLInputElement).value).toBe('draft')
    fireEvent.click(screen.getByRole('button', { name: 'Runtime' }))
    expect($simorghWorkOpen.get()).toBe(false)
  })
})
