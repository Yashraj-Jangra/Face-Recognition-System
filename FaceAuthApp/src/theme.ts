/**
 * theme.ts — FaceAuth design system
 * Dark-first, high-contrast, OLED-friendly palette.
 */
export const colors = {
  // Background layers
  bg:         '#0A0E1A',
  bgCard:     '#111827',
  bgElevated: '#1C2333',

  // Accent
  primary:    '#00D4FF',  // electric cyan
  primaryDim: '#0099BB',
  secondary:  '#7C3AED',  // violet
  success:    '#10B981',  // emerald
  warning:    '#F59E0B',  // amber
  danger:     '#EF4444',  // red

  // Text
  textPrimary:   '#F1F5F9',
  textSecondary: '#94A3B8',
  textMuted:     '#475569',

  // Borders
  border:     '#1E293B',
  borderGlow: 'rgba(0, 212, 255, 0.3)',

  // Overlays
  overlay:    'rgba(10, 14, 26, 0.85)',
  glassLight: 'rgba(255,255,255,0.05)',
};

export const spacing = {
  xs: 4, sm: 8, md: 16, lg: 24, xl: 32, xxl: 48,
};

export const radius = {
  sm: 8, md: 12, lg: 16, xl: 24, full: 9999,
};

export const typography = {
  h1: { fontSize: 28, fontWeight: '700' as const, color: colors.textPrimary },
  h2: { fontSize: 22, fontWeight: '600' as const, color: colors.textPrimary },
  h3: { fontSize: 18, fontWeight: '600' as const, color: colors.textPrimary },
  body: { fontSize: 15, fontWeight: '400' as const, color: colors.textSecondary },
  caption: { fontSize: 12, fontWeight: '400' as const, color: colors.textMuted },
  label: { fontSize: 13, fontWeight: '500' as const, color: colors.textSecondary },
};
