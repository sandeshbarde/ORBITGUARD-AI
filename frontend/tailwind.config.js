/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        space: {
          navy: '#050914',
          panel: '#0B1424',
          card: '#0F1A2E',
          border: 'rgba(0, 217, 255, 0.16)',
        },
        orbit: {
          cyan: '#00D9FF',
          blue: '#3478F6',
          purple: '#9865FF',
          amber: '#FFB547',
          red: '#FF4D64',
          success: '#2CE6A6',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        glass: '0 8px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05)',
        glowCyan: '0 0 20px rgba(0, 217, 255, 0.2)',
      },
    },
  },
  plugins: [],
};
