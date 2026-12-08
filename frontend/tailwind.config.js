/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"] },
      colors: {
        navy: { 50: "#f1f4fa", 100: "#e2e8f4", 200: "#c5d0e6", 400: "#5b6f9a", 500: "#3a4f7d", 600: "#26396a", 700: "#1b2b55", 800: "#142142", 900: "#0d1630" },
        canvas: "#f6f7f9",
      },
      boxShadow: { card: "0 1px 2px rgba(16,24,40,0.04), 0 1px 3px rgba(16,24,40,0.06)" },
    },
  },
  plugins: [],
};
