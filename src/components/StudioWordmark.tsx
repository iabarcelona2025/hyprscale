export function StudioWordmark() {
  return (
    <div className="studio-wordmark relative z-10 shrink-0">
      <div className="studio-wordmark-title" role="img" aria-label="HYPR SCALE">
        <span aria-hidden="true" className="italic tracking-[0.08em] text-[#8cc71a] studio-brand-shadow-hypr">HYPR</span>
        <span aria-hidden="true" className="isolate inline-flex items-center studio-brand-shadow-scale">
          <span className="relative inline-block z-[5] scale-letter-first text-[0.72em] leading-none" style={{ fontWeight: 300, fontVariationSettings: '"wght" 300' }}>S</span>
          <span className="relative inline-block z-[4] scale-letter-emerge text-[0.84em] leading-none" style={{ fontWeight: 318, fontVariationSettings: '"wght" 318', animationDelay: '240ms' }}>C</span>
          <span className="relative inline-block z-[3] scale-letter-emerge text-[0.96em] leading-none" style={{ fontWeight: 336, fontVariationSettings: '"wght" 336', animationDelay: '340ms' }}>A</span>
          <span className="relative inline-block z-[2] scale-letter-emerge text-[1.08em] leading-none" style={{ fontWeight: 354, fontVariationSettings: '"wght" 354', animationDelay: '440ms' }}>L</span>
          <span className="relative inline-block z-[1] scale-letter-emerge text-[1.22em] leading-none" style={{ fontWeight: 372, fontVariationSettings: '"wght" 372', animationDelay: '540ms' }}>E</span>
        </span>
      </div>
      <p className="studio-wordmark-subtitle">HYPRFRAME.COM UPSCALER</p>
    </div>
  );
}
