import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#081224",
          900: "#0F1E36",
          800: "#172C4D",
          700: "#223E6B",
        },
        accent: {
          500: "#E85D04",
          600: "#C84E02",
        },
      },
    },
  },
  plugins: [],
} satisfies Config;
