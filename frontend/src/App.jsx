import { useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Eye,
  Info,
  Loader2,
  Lock,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import CompareSlider from './components/CompareSlider'

const ACCEPTED_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp']

function readImageInfo(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = reader.result
      const img = new Image()
      img.onload = () => {
        resolve({
          file,
          name: file.name,
          width: img.naturalWidth,
          height: img.naturalHeight,
          previewUrl: dataUrl,
        })
      }
      img.onerror = () => reject(new Error('Could not decode image'))
      img.src = dataUrl
    }
    reader.onerror = () => reject(new Error('Could not read file'))
    reader.readAsDataURL(file)
  })
}

function UploadCard({
  tag,
  label,
  description,
  slotData,
  onSelectFile,
  onClear,
  roleBadge, // 'original' | 'derived' | null
}) {
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef(null)

  async function handleFiles(fileList) {
    const file = fileList?.[0]
    if (!file) return
    await onSelectFile(file)
  }

  return (
    <div
      className={`upload-card ${roleBadge === 'original' ? 'winner' : roleBadge === 'derived' ? 'derived' : ''}`}
    >
      <div className="card-head">
        <div>
          <span className="card-tag">{tag}</span>
          <h2 className="card-label">{label}</h2>
          <p className="card-desc">{description}</p>
        </div>

        {roleBadge === 'original' && (
          <span className="status-badge original">
            <CheckCircle2 size={14} /> LIKELY ORIGINAL
          </span>
        )}
        {roleBadge === 'derived' && (
          <span className="status-badge derived">
            <AlertTriangle size={14} /> LIKELY DERIVED / ALTERED
          </span>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        hidden
        onChange={(e) => {
          handleFiles(e.target.files)
          e.target.value = ''
        }}
      />

      {!slotData ? (
        <div
          className={`drop-area ${dragging ? 'dragging' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            handleFiles(e.dataTransfer.files)
          }}
        >
          <div className="drop-icon-circle">
            <Upload size={26} />
          </div>
          <div className="drop-title">Drag and drop your {tag === 'IMAGE 01' ? 'first' : 'second'} image here</div>
          <div className="drop-sub">Or browse files</div>
          <div className="drop-formats">Supports JPG, JPEG, PNG and WEBP</div>
        </div>
      ) : (
        <div className="preview-wrap">
          <div className="preview-img-box">
            <img src={slotData.previewUrl} alt={slotData.name} />
          </div>
          <div className="file-meta-row">
            <div style={{ minWidth: 0 }}>
              <div className="file-name" title={slotData.name}>{slotData.name}</div>
              <div className="file-dims">{slotData.width} × {slotData.height} px</div>
            </div>
            <div className="file-actions">
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                onClick={() => inputRef.current?.click()}
              >
                <RefreshCw size={12} /> Replace
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                onClick={onClear}
              >
                <Trash2 size={12} /> Remove
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

const MODAL_CONTENT = {
  how: {
    title: 'How ProofAnchor Works',
    icon: Sparkles,
    paragraphs: [
      'Upload any two images in any order. ProofAnchor never assumes the first uploaded image is the original.',
      'Our forensic pipeline investigates geometric crop relationships (SIFT + RANSAC), neural manipulation heatmaps (TruFor + Noiseprint++), JPEG quantization and Error Level Analysis, and optional camera PRNU fingerprints to identify the likely source and derived copy.',
    ],
  },
  about: {
    title: 'About ProofAnchor',
    icon: ShieldCheck,
    paragraphs: [
      'ProofAnchor combines cryptographic content provenance with multi-layer digital image forensics so anyone can investigate which image came first when metadata is stripped or altered.',
      'All confidence levels and model statuses are reported transparently without fabricating unavailable outputs.',
    ],
  },
  privacy: {
    title: 'Privacy & Honest Limits',
    icon: Lock,
    paragraphs: [
      'Images uploaded for comparison are analyzed in memory to compute geometric, frequency, compression, and neural manipulation evidence.',
      'Important: Visual forensic models provide supporting indicators, not mathematical proof. Capture-time authenticity can only be cryptographically established with a trusted hardware capture signature.',
    ],
  },
}

export default function App() {
  const [image01, setImage01] = useState(null)
  const [image02, setImage02] = useState(null)
  const [comparing, setComparing] = useState(false)
  const [loadingSample, setLoadingSample] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [visualMode, setVisualMode] = useState('heatmap')
  const [showEvidence, setShowEvidence] = useState(false)
  const [modalKey, setModalKey] = useState(null)

  async function handleSelect(slot, file) {
    setError('')
    if (!ACCEPTED_TYPES.includes(file.type) && !/\.(jpe?g|png|webp)$/i.test(file.name)) {
      setError('Please choose a valid JPG, JPEG, PNG, or WEBP image.')
      return
    }
    try {
      const info = await readImageInfo(file)
      if (slot === 1) setImage01(info)
      else setImage02(info)
      setResult(null)
    } catch (err) {
      setError(err.message)
    }
  }

  async function handleCompare() {
    if (!image01 || !image02) return
    setComparing(true)
    setError('')
    setResult(null)
    setShowEvidence(false)
    try {
      const fd = new FormData()
      fd.append('image_1', image01.file)
      fd.append('image_2', image02.file)
      const res = await fetch('/api/forensics/compare', { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Comparison failed')
      setResult(data)
      setVisualMode(
        data.forensic_results?.image_quality?.edit_detected
          ? 'heatmap'
          : data.forensic_results?.trufor?.status === 'success'
            ? 'trufor'
            : 'crop',
      )
    } catch (err) {
      setError(err.message || 'Unable to reach forensic comparison server.')
    } finally {
      setComparing(false)
    }
  }

  async function loadSamplePair() {
    setLoadingSample(true)
    setError('')
    setResult(null)
    try {
      const origRes = await fetch('/api/samples/sahyadri_scene')
      if (!origRes.ok) throw new Error('Could not load sample image')
      const origBlob = await origRes.blob()
      const origFile = new File([origBlob], 'original_landscape.png', { type: 'image/png' })
      const origInfo = await readImageInfo(origFile)

      const trRes = await fetch('/api/transform', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_data_url: origInfo.previewUrl,
          steps: [
            { type: 'crop', params: { keep: 0.62, position: 'center' } },
            { type: 'add_text_overlay', params: { text: 'BREAKING: EDITED COPY' } },
            { type: 'jpeg_compress', params: { quality: 32 } },
          ],
        }),
      })
      const trData = await trRes.json()
      if (!trRes.ok) throw new Error(trData.detail || 'Could not create sample derived image')
      const derivRes = await fetch(trData.output_data_url)
      const derivBlob = await derivRes.blob()
      const derivFile = new File([derivBlob], 'cropped_edited_copy.jpg', { type: 'image/jpeg' })
      const derivInfo = await readImageInfo(derivFile)

      // Upload derived image first (Image 01) and original second (Image 02)
      setImage01(derivInfo)
      setImage02(origInfo)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoadingSample(false)
    }
  }

  function getRoleFor(slotKey) {
    if (!result || !result.likely_original) return null
    if (result.likely_original === slotKey) return 'original'
    if (result.likely_derived === slotKey) return 'derived'
    return null
  }

  function verdictHeadline() {
    if (!result) return { title: '', sub: '', tone: 'neutral' }
    if (result.verdict === 'UNRELATED_IMAGES') {
      return {
        title: 'Unrelated Images',
        sub: 'These two photographs do not share matching geometric scene features.',
        tone: 'neutral',
      }
    }
    if (!result.likely_original) {
      return {
        title: result.verdict === 'DISPUTED_ORIGIN' ? 'Disputed Origin — Conflicting Clues' : 'Inconclusive Comparison',
        sub: 'Forensic clues are either conflicting or insufficient to identify which image is the original source.',
        tone: 'warning',
      }
    }
    const origName = result.likely_original === 'image_1' ? 'Image 01' : 'Image 02'
    const derivName = result.likely_derived === 'image_1' ? 'Image 01' : 'Image 02'
    return {
      title: `${origName} is more likely the original source.`,
      sub: `${derivName} shows forensic indicators of being cropped, compressed, or altered from ${origName}.`,
      tone: 'success',
    }
  }

  const vInfo = verdictHeadline()
  const fr = result?.forensic_results || {}
  const visuals = fr.image_quality?.visuals || {}
  const truforVis = fr.trufor?.visuals || {}
  const activeModal = modalKey ? MODAL_CONTENT[modalKey] : null

  return (
    <div>
      {/* Top Navigation Bar */}
      <header className="navbar">
        <div className="navbar-inner">
          <a href="#top" className="brand" onClick={(e) => e.preventDefault()}>
            <div className="brand-logo">
              <ShieldCheck size={22} />
            </div>
            <div>
              <div className="brand-name">ProofAnchor</div>
              <div className="brand-sub">Intelligent Image Authenticity Detection</div>
            </div>
          </a>

          <nav className="nav-links" aria-label="Primary navigation">
            <button type="button" className="nav-link" onClick={() => setModalKey('how')}>How It Works</button>
            <button type="button" className="nav-link" onClick={() => setModalKey('about')}>About</button>
            <button type="button" className="nav-link" onClick={() => setModalKey('privacy')}>Privacy</button>
          </nav>
        </div>
      </header>

      <main className="page-wrap">
        {/* Hero */}
        <section className="hero">
          <h1>Which Image Is the Original?</h1>
          <p>
            Upload two images and discover their authenticity using advanced digital forensics.
          </p>
          <span className="trust-pill">
            <Sparkles size={14} />
            TruFor + Noiseprint++ + SIFT/RANSAC | Evidence-based comparison
          </span>
        </section>

        {error && (
          <div className="error-banner" role="alert">
            <AlertTriangle size={18} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
        )}

        {/* Two Large Upload Cards */}
        <section className="upload-grid" aria-label="Image upload cards">
          <UploadCard
            tag="IMAGE 01"
            label="First Image"
            description="Upload first image."
            slotData={image01}
            onSelectFile={(f) => handleSelect(1, f)}
            onClear={() => {
              setImage01(null)
              setResult(null)
            }}
            roleBadge={getRoleFor('image_1')}
          />

          <UploadCard
            tag="IMAGE 02"
            label="Second Image"
            description="Upload second image."
            slotData={image02}
            onSelectFile={(f) => handleSelect(2, f)}
            onClear={() => {
              setImage02(null)
              setResult(null)
            }}
            roleBadge={getRoleFor('image_2')}
          />
        </section>

        {/* Primary Action */}
        <div className="action-bar">
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleCompare}
            disabled={!image01 || !image02 || comparing}
          >
            {comparing ? <Loader2 size={19} className="spin" /> : <Eye size={19} />}
            {comparing ? 'Running Forensic Pipeline…' : 'COMPARE IMAGES'}
            {!comparing && <ArrowRight size={18} />}
          </button>

          <button
            type="button"
            className="btn btn-ghost"
            onClick={loadSamplePair}
            disabled={loadingSample || comparing}
          >
            {loadingSample ? <Loader2 size={14} className="spin" /> : <Sparkles size={14} />}
            {loadingSample ? 'Preparing Sample Pair…' : 'Try a sample comparison'}
          </button>
        </div>

        {/* Result Screen */}
        {result && (
          <section className="result-panel" aria-live="polite">
            <div className={`verdict-header ${vInfo.tone}`}>
              <div>
                <div className="verdict-title">{vInfo.title}</div>
                <p className="verdict-sub">{vInfo.sub}</p>
                {result.transformations_detected?.length > 0 && (
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
                    {result.transformations_detected.map((t) => (
                      <span
                        key={t}
                        style={{
                          fontSize: '0.73rem',
                          fontWeight: 700,
                          padding: '3px 9px',
                          borderRadius: 999,
                          background: '#FFEDD5',
                          color: '#EA580C',
                        }}
                      >
                        {t.replace(/_/g, ' ')}
                      </span>
                    ))}
                  </div>
                )}
              </div>
              <span className="confidence-pill">
                Forensic Confidence: {result.confidence}
              </span>
            </div>

            <div className="result-cols">
              <div className="info-box">
                <h3>
                  <CheckCircle2 size={17} color="#16A34A" />
                  Supporting Evidence
                </h3>
                <ul className="clean-list">
                  {result.evidence.map((item, idx) => (
                    <li key={idx}>
                      <CheckCircle2 size={15} color="#16A34A" style={{ flexShrink: 0, marginTop: 3 }} />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="info-box">
                <h3>
                  <Info size={17} color="#D97706" />
                  Limitations &amp; Capture Auth
                </h3>
                <ul className="clean-list">
                  {result.limitations.map((item, idx) => (
                    <li key={idx}>
                      <AlertTriangle size={15} color="#D97706" style={{ flexShrink: 0, marginTop: 3 }} />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            {/* Visual Comparison */}
            {(visuals.heatmap_data_url || visuals.crop_map_data_url || truforVis.image_1_heatmap_url || (visuals.aligned_1_url && visuals.aligned_2_url)) && (
              <div className="visual-box">
                <div className="visual-head">
                  <strong style={{ fontSize: '0.95rem' }}>Manipulation &amp; Structural Comparison</strong>
                  <div className="segmented">
                    {visuals.heatmap_data_url && (
                      <button
                        type="button"
                        className={`seg-btn ${visualMode === 'heatmap' ? 'active' : ''}`}
                        onClick={() => setVisualMode('heatmap')}
                      >
                        Diff Heatmap
                      </button>
                    )}
                    {truforVis.image_1_heatmap_url && (
                      <button
                        type="button"
                        className={`seg-btn ${visualMode === 'trufor' ? 'active' : ''}`}
                        onClick={() => setVisualMode('trufor')}
                      >
                        TruFor AI Maps
                      </button>
                    )}
                    {visuals.crop_map_data_url && (
                      <button
                        type="button"
                        className={`seg-btn ${visualMode === 'crop' ? 'active' : ''}`}
                        onClick={() => setVisualMode('crop')}
                      >
                        Crop Region
                      </button>
                    )}
                    {visuals.aligned_1_url && visuals.aligned_2_url && (
                      <button
                        type="button"
                        className={`seg-btn ${visualMode === 'slider' ? 'active' : ''}`}
                        onClick={() => setVisualMode('slider')}
                      >
                        Compare Slider
                      </button>
                    )}
                  </div>
                </div>

                {visualMode === 'heatmap' && visuals.heatmap_data_url && (
                  <div className="visual-frame">
                    <img src={visuals.heatmap_data_url} alt="Difference localization heatmap" />
                  </div>
                )}

                {visualMode === 'trufor' && truforVis.image_1_heatmap_url && (
                  <div className="result-cols" style={{ marginBottom: 0 }}>
                    <div className="visual-frame">
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, marginBottom: 6 }}>
                        Image 01 TruFor Heatmap (score: {fr.trufor?.metrics?.image_1?.integrity_anomaly_score})
                      </div>
                      <img src={truforVis.image_1_heatmap_url} alt="Image 01 TruFor heatmap" />
                    </div>
                    <div className="visual-frame">
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, marginBottom: 6 }}>
                        Image 02 TruFor Heatmap (score: {fr.trufor?.metrics?.image_2?.integrity_anomaly_score})
                      </div>
                      <img src={truforVis.image_2_heatmap_url} alt="Image 02 TruFor heatmap" />
                    </div>
                  </div>
                )}

                {visualMode === 'crop' && visuals.crop_map_data_url && (
                  <div className="visual-frame">
                    <img src={visuals.crop_map_data_url} alt="Surviving crop region" />
                  </div>
                )}

                {visualMode === 'slider' && visuals.aligned_1_url && visuals.aligned_2_url && (
                  <CompareSlider
                    beforeUrl={visuals.aligned_1_url}
                    afterUrl={visuals.aligned_2_url}
                    beforeLabel="Image 01 (Aligned)"
                    afterLabel="Image 02 (Aligned)"
                  />
                )}
              </div>
            )}

            {/* Collapsible View Forensic Evidence */}
            <div style={{ marginTop: 18, paddingTop: 14, borderTop: '1px solid var(--border)' }}>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => setShowEvidence((s) => !s)}
                style={{ width: '100%', justifyContent: 'space-between' }}
              >
                <span>View Forensic Evidence</span>
                {showEvidence ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
              </button>

              {showEvidence && (
                <div className="result-cols" style={{ marginTop: 14, marginBottom: 0 }}>
                  <div className="info-box" style={{ padding: 14 }}>
                    <h3>Crop &amp; Feature Matching ({fr.crop_detection?.status})</h3>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'grid', gap: 4 }}>
                      <div>{fr.crop_detection?.findings?.[0]}</div>
                      <div>
                        SIFT Keypoints: Img 1 = <strong>{fr.crop_detection?.metrics?.keypoints_image_1}</strong> · Img 2 = <strong>{fr.crop_detection?.metrics?.keypoints_image_2}</strong>
                      </div>
                      <div>
                        RANSAC Inliers: 1→2 = <strong>{fr.crop_detection?.metrics?.inliers_1_to_2 ?? 0}</strong> · 2→1 = <strong>{fr.crop_detection?.metrics?.inliers_2_to_1 ?? 0}</strong>
                      </div>
                    </div>
                  </div>

                  <div className="info-box" style={{ padding: 14 }}>
                    <h3>Image Quality &amp; Frequency ({fr.image_quality?.status})</h3>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'grid', gap: 4 }}>
                      <div>
                        Overlap Area Ratio (2/1): <strong>{fr.image_quality?.metrics?.overlap_res_ratio_2_over_1}×</strong> · Sharpness (2/1): <strong>{fr.image_quality?.metrics?.sharpness_ratio_2_over_1}×</strong>
                      </div>
                      <div>
                        FFT High-Freq (2/1): <strong>{fr.image_quality?.metrics?.fft_ratio_2_over_1}×</strong> · SSIM: <strong>{fr.image_quality?.global_ssim}</strong>
                      </div>
                      <div>
                        CFA Trace: Img 1 = <strong>{fr.image_quality?.metrics?.image_1?.cfa_periodicity}</strong> · Img 2 = <strong>{fr.image_quality?.metrics?.image_2?.cfa_periodicity}</strong>
                      </div>
                    </div>
                  </div>

                  <div className="info-box" style={{ padding: 14 }}>
                    <h3>Compression &amp; CAT-Net ({fr.jpeg_analysis?.status} / CAT-Net: {fr.catnet?.status})</h3>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'grid', gap: 4 }}>
                      <div>
                        Img 1: {fr.jpeg_analysis?.metrics?.image_1?.format} · Blockiness <strong>{fr.jpeg_analysis?.metrics?.image_1?.blockiness}</strong> · ELA <strong>{fr.jpeg_analysis?.metrics?.image_1?.mean_ela}</strong> · Q-mean <strong>{fr.jpeg_analysis?.metrics?.image_1?.qtable_mean ?? 'N/A'}</strong>
                      </div>
                      <div>
                        Img 2: {fr.jpeg_analysis?.metrics?.image_2?.format} · Blockiness <strong>{fr.jpeg_analysis?.metrics?.image_2?.blockiness}</strong> · ELA <strong>{fr.jpeg_analysis?.metrics?.image_2?.mean_ela}</strong> · Q-mean <strong>{fr.jpeg_analysis?.metrics?.image_2?.qtable_mean ?? 'N/A'}</strong>
                      </div>
                      <div>{fr.catnet?.findings?.[0]}</div>
                    </div>
                  </div>

                  <div className="info-box" style={{ padding: 14 }}>
                    <h3>TruFor ({fr.trufor?.status}), Noiseprint++ ({fr.noiseprint?.status}) &amp; PRNU ({fr.prnu?.status})</h3>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', display: 'grid', gap: 4 }}>
                      {fr.trufor?.status === 'success' ? (
                        <div>
                          TruFor Anomaly: Img 1 = <strong>{fr.trufor?.metrics?.image_1?.integrity_anomaly_score}</strong> ({fr.trufor?.metrics?.image_1?.tampered_area_pct}%) · Img 2 = <strong>{fr.trufor?.metrics?.image_2?.integrity_anomaly_score}</strong> ({fr.trufor?.metrics?.image_2?.tampered_area_pct}%)
                        </div>
                      ) : (
                        <div>{fr.trufor?.findings?.[0]}</div>
                      )}
                      <div>{fr.noiseprint?.findings?.[0]}</div>
                      <div>{fr.prnu?.findings?.[0]}</div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </section>
        )}
      </main>

      {/* Info Modal */}
      {activeModal && (
        <div className="modal-backdrop" onClick={() => setModalKey(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <div className="brand-logo" style={{ width: 34, height: 34, borderRadius: 10 }}>
                  <activeModal.icon size={18} />
                </div>
                <h2 style={{ fontSize: '1.12rem', fontWeight: 700 }}>{activeModal.title}</h2>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                onClick={() => setModalKey(null)}
                aria-label="Close modal"
              >
                <X size={16} />
              </button>
            </div>
            <div style={{ display: 'grid', gap: 12, color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
              {activeModal.paragraphs.map((p, i) => (
                <p key={i}>{p}</p>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
