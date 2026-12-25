import { useRef, useState } from 'react'

export default function CompareSlider({ beforeUrl, afterUrl, beforeLabel = 'Signed Original', afterLabel = 'Received / Aligned' }) {
  const [pos, setPos] = useState(50)
  const boxRef = useRef(null)

  const handleMove = (clientX) => {
    if (!boxRef.current) return
    const rect = boxRef.current.getBoundingClientRect()
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100))
    setPos(pct)
  }

  return (
    <div>
      <div
        ref={boxRef}
        className="compare-slider"
        onMouseMove={(e) => {
          if (e.buttons === 1) handleMove(e.clientX)
        }}
        onClick={(e) => handleMove(e.clientX)}
        onTouchMove={(e) => {
          if (e.touches[0]) handleMove(e.touches[0].clientX)
        }}
      >
        <img src={afterUrl} alt={afterLabel} draggable={false} />
        <div
          className="compare-overlay"
          style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
        >
          <img src={beforeUrl} alt={beforeLabel} draggable={false} />
        </div>
        <div className="compare-divider" style={{ left: `${pos}%` }} />
      </div>
      <input
        type="range"
        min={0}
        max={100}
        value={Math.round(pos)}
        onChange={(e) => setPos(Number(e.target.value))}
        style={{ marginTop: 8 }}
        aria-label="Comparison slider"
      />
      <div className="compare-labels">
        <span>← {beforeLabel}</span>
        <span>{afterLabel} →</span>
      </div>
    </div>
  )
}
