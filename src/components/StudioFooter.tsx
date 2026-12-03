export function StudioFooter() {
  return (
    <footer className="shrink-0 border-t border-[#26262c] px-3 py-2">
      <p
        className="flex flex-wrap items-center justify-center gap-x-2 text-center text-[8px] uppercase tracking-[0.1em] text-[#71717a] opacity-60"
        style={{ fontFamily: 'Inter, sans-serif' }}
      >
        <span className="text-[7px]">© 2025 Hyprframe. All rights reserved.</span>
        <span aria-hidden="true" className="h-3 w-px bg-[#71717a]/60" />
        <a href="https://hyprframe.com/cookie-policy.html" className="transition-colors hover:text-[#d4d4d8] focus-visible:text-[#d4d4d8]">
          Cookie policy
        </a>
        <a href="https://hyprframe.com/cookie-policy.html#analyticsTitle" className="normal-case transition-colors hover:text-[#d4d4d8] focus-visible:text-[#d4d4d8]">
          Cookie settings
        </a>
      </p>
    </footer>
  );
}
