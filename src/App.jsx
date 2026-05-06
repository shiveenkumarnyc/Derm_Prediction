import { useState, useEffect, useRef, useCallback } from "react";

/* ═══════════════════════════════════════════════════════════
   PRE-TRAINED MODEL COEFFICIENTS (scikit-learn)
   Trained on synthetic study-derived datasets from:
     - Cho 2005 (melanoma, n=3035)
     - Holly 1987 (melanoma, n=260)
     - Landi 2001 (melanoma, n=362)
     - Photosynthesis study (vitamin D, n=30)
     - Krause 2018 kidney disease (vitamin D, n=12 obs)
   ═══════════════════════════════════════════════════════════ */
const M = {
  cho: {
    intercept: -1.712065,
    coef: [0.29133, 0.237859, 0.148925, 0.415383, 0.427922, 0.294314, -0.218019],
    mean: [45.829, 0.1703, 0.0474, 2.0862, 3.5596, 1.8165, 1.0099],
    std: [12.1096, 0.3759, 0.2126, 3.0576, 3.3539, 0.9293, 0.7673],
  },
  holly: {
    intercept: -0.119837,
    coef: [-0.09414, 0.002729, 0.880802, 0.925619, 0.166564, 0.299353, 0.317792, 0.177145],
    mean: [47.3692, 0.4962, 49.4654, 1.4077, 0.9808, 0.3115, 0.0923, 0.5869],
    std: [11.4184, 0.5, 38.76, 2.0947, 1.0541, 0.4631, 0.2895, 0.3847],
  },
  landi: {
    intercept: 0.052343,
    coef: [0.191157, -0.042299, 0.477042, 0.262637, 0.482372, 0.292359, 0.550961, 0.30407, -0.201072, -0.348268, 0.038666, 0.662323],
    mean: [46.884, 0.4862, 1.3785, 0.8094, 1.3481, 0.9807, 0.3702, 48.884, 0.663, 0.1934, 0.4392, 1.4515],
    std: [12.4656, 0.4998, 0.8025, 0.6645, 0.6483, 0.7147, 0.4378, 45.3215, 1.5793, 0.3949, 0.4963, 0.593],
  },
  photo: {
    reg_intercept: 2.8367,
    reg_coef: [-0.3462, 0.6652, -2.2565, 0.09, -1.3032, 0.9734, 1.9658, -0.1372, -0.2828, 0.0876, 1.5253],
    log_intercept: 2.1507,
    log_coef: [-0.562, 0.0778, -0.5197, -0.0332, 0.5769, -0.0307, 0.0354, -0.0394, 0.3006, 0.0848, 1.9234],
    mean: [41.367, 0.5, 3.433, 2.7, 5.257, 43.12, 21.317, 20.5, 12.667, 7.49, 56.887],
    std: [12.43, 0.5, 1.407, 1.242, 2.277, 20.047, 7.878, 16.5, 16.819, 2.989, 12.979],
  },
  kidney: {
    mean: [62, 0.5, 7.333, 404],
    std: [3.24, 0.5, 5.735, 371.567],
    vitD_25: { intercept: 48.5, coef: [1.779, 1.127, 31.61, -8.665] },
    vitD_1_25: { intercept: 14.417, coef: [0.413, 0.265, 3.283, 0.202] },
    iPTH: { intercept: 11.083, coef: [0.222, -0.588, -1.899, 0.47] },
    systolic_bp: { intercept: 137.083, coef: [-1.175, -0.343, -4.464, 0.269] },
  },
};

const sig = (x) => 1 / (1 + Math.exp(-x));
const pr = (coef, intercept, mn, sd, raw) => {
  const sc = raw.map((v, i) => (v - mn[i]) / sd[i]);
  return intercept + sc.reduce((s, v, i) => s + v * coef[i], 0);
};

/* ─── Animated number ─── */
function AN({ value, suffix = "", dec = 1 }) {
  const [d, setD] = useState(0);
  const r = useRef(null);
  useEffect(() => {
    const e = value,
      t0 = performance.now();
    function tick(now) {
      const p = Math.min((now - t0) / 900, 1);
      setD((1 - Math.pow(1 - p, 3)) * e);
      if (p < 1) r.current = requestAnimationFrame(tick);
    }
    r.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(r.current);
  }, [value]);
  return (
    <span>
      {d.toFixed(dec)}
      {suffix}
    </span>
  );
}

/* ─── Gauge ─── */
function Gauge({ value, min, max, label, unit, color, refR }) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  return (
    <div style={{ flex: 1, minWidth: 155 }}>
      <div style={{ fontSize: 10.5, textTransform: "uppercase", letterSpacing: 1.4, color: "#8a9bb0", marginBottom: 5, fontFamily: "var(--sans)" }}>{label}</div>
      <div style={{ fontSize: 28, fontWeight: 700, color, fontFamily: "var(--serif)", lineHeight: 1 }}>
        <AN value={value} suffix={` ${unit}`} />
      </div>
      <div style={{ height: 5, background: "#1e293b", borderRadius: 3, marginTop: 9, overflow: "hidden", position: "relative" }}>
        <div style={{ position: "absolute", left: 0, top: 0, height: "100%", width: `${pct}%`, background: `linear-gradient(90deg,${color}88,${color})`, borderRadius: 3, transition: "width 0.9s cubic-bezier(.23,1,.32,1)" }} />
      </div>
      {refR && <div style={{ fontSize: 9.5, color: "#64748b", marginTop: 4 }}>Ref: {refR}</div>}
    </div>
  );
}

/* ─── Risk Ring ─── */
function RiskRing({ pct, color, size = 140 }) {
  const r = size / 2 - 10,
    circ = 2 * Math.PI * r,
    off = circ * (1 - Math.min(pct, 100) / 100);
  return (
    <div style={{ position: "relative", width: size, height: size }}>
      <svg width={size} height={size} style={{ transform: "rotate(-90deg)" }}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#1e293b" strokeWidth={7} />
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth={7} strokeDasharray={circ} strokeDashoffset={off} strokeLinecap="round" style={{ transition: "stroke-dashoffset 1.2s cubic-bezier(.23,1,.32,1)" }} />
      </svg>
      <div style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
        <div style={{ fontSize: 32, fontWeight: 700, color, fontFamily: "var(--serif)" }}>
          <AN value={pct} suffix="%" />
        </div>
        <div style={{ fontSize: 10, color: "#64748b", marginTop: 2 }}>Ensemble Score</div>
      </div>
    </div>
  );
}

/* ─── Shared styles ─── */
const css = {
  inp: { width: "100%", padding: "10px 14px", background: "#0f172a", border: "1px solid #334155", borderRadius: 8, color: "#e2e8f0", fontSize: 14, fontFamily: "var(--sans)", outline: "none", boxSizing: "border-box" },
  lbl: { display: "block", fontSize: 10.5, textTransform: "uppercase", letterSpacing: 1.2, color: "#94a3b8", marginBottom: 5, fontFamily: "var(--sans)" },
  btnP: { padding: "14px 36px", background: "linear-gradient(135deg,#0ea5e9,#6366f1)", color: "#fff", border: "none", borderRadius: 10, fontSize: 15, fontWeight: 600, cursor: "pointer", fontFamily: "var(--sans)", transition: "transform 0.15s", boxShadow: "0 4px 24px #0ea5e944", width: "100%" },
  btnB: { padding: "10px 20px", background: "transparent", border: "1px solid #334155", color: "#94a3b8", borderRadius: 8, fontSize: 13, cursor: "pointer", fontFamily: "var(--sans)" },
  card: { background: "#111827", border: "1px solid #1e293b", borderRadius: 16, padding: 28 },
  sep: { height: 1, background: "#1e293b", margin: "4px 0" },
};
const FR = ({ children }) => <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>{children}</div>;
const F = ({ l, children }) => (
  <div>
    <label style={css.lbl}>{l}</label>
    {children}
  </div>
);
const Sec = ({ color, l }) => <div style={{ fontSize: 11.5, textTransform: "uppercase", letterSpacing: 1.5, color, fontWeight: 600, marginBottom: -4 }}>{l}</div>;
const Badge = ({ label, color, icon }) => (
  <div style={{ display: "inline-flex", alignItems: "center", gap: 8, background: `${color}18`, border: `1px solid ${color}40`, borderRadius: 30, padding: "8px 20px", fontSize: 14, fontWeight: 600, color, fontFamily: "var(--sans)" }}>
    <span style={{ fontSize: 18 }}>{icon}</span>
    {label}
  </div>
);

/* ═══════════════════════════════════════════════════════════
   MAIN APPLICATION
   ═══════════════════════════════════════════════════════════ */
export default function App() {
  const [screen, setScreen] = useState("home");
  const [res, setRes] = useState(null);
  const [anim, setAnim] = useState(true);
  const nav = useCallback((s) => {
    setAnim(false);
    setTimeout(() => {
      setScreen(s);
      setRes(null);
      setAnim(true);
    }, 200);
  }, []);

  // ── Melanoma form state ──
  const [mAge, sMA] = useState(45);
  const [mSex, sMS] = useState("female");
  const [mHair, sMH] = useState("dark_brown");
  const [mNevi, sMN] = useState(5);
  const [mSB, sMSB] = useState(2);
  const [mFam, sMF] = useState("no");
  const [mDys, sMD] = useState("none");
  const [mPC, sMPC] = useState("no");
  const [mEye, sME] = useState("medium");
  const [mSkin, sMSk] = useState("medium");
  const [mTan, sMT] = useState("medium");
  const [mSunbed, sMSbd] = useState("no");
  const [mSunscr, sMScr] = useState("no");
  const [mUV, sMUV] = useState(1.0);

  // ── Photo form state ──
  const [pAge, sPA] = useState(40);
  const [pSex, sPS] = useState("Female");
  const [pSk, sPSk] = useState("III");
  const [pSn, sPSn] = useState("Summer");
  const [pUV, sPUV] = useState(5);
  const [pExp, sPE] = useState(30);
  const [pBSA, sPB] = useState(20);
  const [pSPF, sPSPF] = useState(15);
  const [pSup, sPSup] = useState(0);
  const [pDiet, sPD] = useState(5);
  const [pBas, sPBas] = useState(50);

  // ── Kidney form state ──
  const [kAge, sKA] = useState(60);
  const [kSex, sKS] = useState("Male");
  const [kWk, sKW] = useState(8);
  const [kDs, sKD] = useState(315);

  /* ── Run melanoma ensemble ── */
  const runMel = () => {
    const sx = mSex === "male" ? 1 : 0;
    const hCho = { black: 0, dark_brown: 1, light_brown: 2, blond: 3, red: 4 }[mHair] || 1;
    const hHol = ["black", "dark_brown", "light_brown"].includes(mHair) ? 0 : 1;
    const hLan = { black: 0, dark_brown: 1, light_brown: 2, blond: 3, red: 4 }[mHair] || 1;
    const eNum = { dark: 0, medium: 1, light: 2 }[mEye] || 1;
    const skNum = { dark_olive: 0, medium: 1, light: 2 }[mSkin] || 1;
    const tNum = { high: 0, medium: 1, low: 2 }[mTan] || 1;
    const dHol = mDys === "none" ? 0 : mDys === "six_or_more" ? 6 : 3;
    const dLan = mDys === "none" ? 0 : mDys === "six_or_more" ? 1 : 0.5;
    const fam = mFam === "yes" ? 1 : 0;
    const pc = mPC === "yes" ? 1 : 0;
    const sb = mSunbed === "yes" ? 1 : 0;
    const sc = mSunscr === "yes" ? 1 : 0;
    const sbNum = Math.min(mSB, 3);

    const pC = sig(pr(M.cho.coef, M.cho.intercept, M.cho.mean, M.cho.std, [mAge, sx, fam, mNevi, mSB, hCho, mUV]));
    const pH = sig(pr(M.holly.coef, M.holly.intercept, M.holly.mean, M.holly.std, [mAge, sx, mNevi, dHol, sbNum, hHol, pc, mUV]));
    const pL = sig(pr(M.landi.coef, M.landi.intercept, M.landi.mean, M.landi.std, [mAge, sx, hLan, eNum, skNum, tNum, dLan, mNevi, mSB, sb, sc, mUV]));
    const avg = (pC + pH + pL) / 3;
    setRes({ type: "mel", pC, pH, pL, avg, cat: avg >= 0.55 ? "High" : avg >= 0.3 ? "Moderate" : "Low" });
  };

  /* ── Run photo model ── */
  const runPhoto = () => {
    const skM = { I: 1, II: 2, III: 3, IV: 4, V: 5, VI: 6 };
    const snM = { Winter: 1, Fall: 2, Spring: 3, Summer: 4 };
    const raw = [pAge, pSex === "Male" ? 1 : 0, skM[pSk], snM[pSn], pUV, pExp, pBSA, pSPF, pSup, pDiet, pBas];
    const m = M.photo;
    const ch = pr(m.reg_coef, m.reg_intercept, m.mean, m.std, raw);
    const sc2 = raw.map((v, i) => (v - m.mean[i]) / m.std[i]);
    const prob = sig(m.log_intercept + sc2.reduce((s, v, i) => s + v * m.log_coef[i], 0));
    setRes({ type: "photo", ch, pred: pBas + ch, prob, st: prob >= 0.5 ? "Sufficient" : "Insufficient" });
  };

  /* ── Run kidney model ── */
  const runKid = () => {
    const raw = [kAge, kSex === "Male" ? 1 : 0, kWk, kDs];
    const m = M.kidney;
    setRes({
      type: "kid",
      v25: pr(m.vitD_25.coef, m.vitD_25.intercept, m.mean, m.std, raw),
      v125: pr(m.vitD_1_25.coef, m.vitD_1_25.intercept, m.mean, m.std, raw),
      ipth: pr(m.iPTH.coef, m.iPTH.intercept, m.mean, m.std, raw),
      sbp: pr(m.systolic_bp.coef, m.systolic_bp.intercept, m.mean, m.std, raw),
    });
  };

  const rc = (c) => (c === "High" ? "#ef4444" : c === "Moderate" ? "#f59e0b" : "#10b981");

  return (
    <div
      style={{
        "--sans": "'DM Sans',sans-serif",
        "--serif": "'Fraunces',serif",
        minHeight: "100vh",
        background: "#0a0f1c",
        fontFamily: "var(--sans)",
        color: "#e2e8f0",
        position: "relative",
        overflow: "hidden",
        margin: 0,
      }}
    >
      <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:wght@400;600;700;900&display=swap" rel="stylesheet" />

      {/* Background grid */}
      <div style={{ position: "fixed", inset: 0, opacity: 0.03, pointerEvents: "none", backgroundImage: "linear-gradient(#94a3b8 1px,transparent 1px),linear-gradient(90deg,#94a3b8 1px,transparent 1px)", backgroundSize: "60px 60px" }} />
      <div style={{ position: "fixed", top: -200, right: -200, width: 600, height: 600, background: "radial-gradient(circle,#6366f118 0%,transparent 70%)", pointerEvents: "none" }} />

      <div
        style={{
          maxWidth: 740,
          margin: "0 auto",
          padding: "36px 24px",
          opacity: anim ? 1 : 0,
          transform: anim ? "translateY(0)" : "translateY(12px)",
          transition: "opacity 0.25s,transform 0.25s",
        }}
      >
        {/* ═══════════════════════════════════
            HOME SCREEN
            ═══════════════════════════════════ */}
        {screen === "home" && (
          <div>
            <div style={{ textAlign: "center", marginBottom: 40 }}>
              <div style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", width: 56, height: 56, borderRadius: 14, marginBottom: 16, background: "linear-gradient(135deg,#0ea5e920,#6366f120)", border: "1px solid #334155" }}>
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#0ea5e9" strokeWidth="1.8">
                  <circle cx="12" cy="12" r="5" />
                  <line x1="12" y1="1" x2="12" y2="3" />
                  <line x1="12" y1="21" x2="12" y2="23" />
                  <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
                  <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
                  <line x1="1" y1="12" x2="3" y2="12" />
                  <line x1="21" y1="12" x2="23" y2="12" />
                </svg>
              </div>
              <h1 style={{ fontFamily: "var(--serif)", fontSize: 30, fontWeight: 900, margin: 0, lineHeight: 1.15, background: "linear-gradient(135deg,#e2e8f0,#94a3b8)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
                Dermatology & Vitamin D
                <br />
                Prediction Engine
              </h1>
              <p style={{ color: "#64748b", fontSize: 13, marginTop: 10, maxWidth: 440, margin: "10px auto 0", lineHeight: 1.6 }}>ML models trained on clinical study data. Select a condition to estimate risk or response.</p>
            </div>

            {/* Melanoma section */}
            <div style={{ fontSize: 10.5, textTransform: "uppercase", letterSpacing: 2, color: "#ef444488", fontWeight: 600, marginBottom: 8, paddingLeft: 4 }}>Melanoma Risk</div>
            <div
              onClick={() => nav("mel")}
              style={{ ...css.card, cursor: "pointer", transition: "all 0.2s", marginBottom: 10 }}
              onMouseEnter={(e) => { e.currentTarget.style.borderColor = "#ef4444"; e.currentTarget.style.transform = "translateY(-2px)"; }}
              onMouseLeave={(e) => { e.currentTarget.style.borderColor = "#1e293b"; e.currentTarget.style.transform = "translateY(0)"; }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 14, marginBottom: 8 }}>
                <div style={{ width: 38, height: 38, borderRadius: 9, background: "#ef444418", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ef4444" strokeWidth="2">
                    <circle cx="12" cy="12" r="10" />
                    <path d="M15 9l-6 6M9 9l6 6" />
                  </svg>
                </div>
                <div>
                  <div style={{ fontSize: 15, fontWeight: 700, fontFamily: "var(--serif)" }}>Melanoma Relative Risk</div>
                  <div style={{ fontSize: 11, color: "#64748b" }}>Ensemble — Cho 2005 · Holly 1987 · Landi 2001</div>
                </div>
              </div>
              <p style={{ fontSize: 12.5, color: "#94a3b8", lineHeight: 1.6, margin: 0 }}>
                Estimates melanoma risk from age, sex, hair/eye/skin color, nevi, dysplastic nevi, sunburn history, tanning, sunbed use, and family history across three independent study cohorts.
              </p>
              <div style={{ display: "flex", gap: 6, marginTop: 12, flexWrap: "wrap" }}>
                {["3,658 participants", "Logistic Regression", "3-Model Ensemble"].map((t) => (
                  <span key={t} style={{ fontSize: 9.5, background: "#ef444410", color: "#ef4444", padding: "3px 10px", borderRadius: 20, border: "1px solid #ef444420" }}>{t}</span>
                ))}
              </div>
            </div>

            {/* Vitamin D section */}
            <div style={{ fontSize: 10.5, textTransform: "uppercase", letterSpacing: 2, color: "#0ea5e988", fontWeight: 600, marginBottom: 8, marginTop: 22, paddingLeft: 4 }}>Vitamin D Response</div>
            {[
              { id: "photo", title: "UV Photosynthesis", sub: "Healthy · 30 subjects · Regression + Classification", color: "#0ea5e9", icon: <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0ea5e9" strokeWidth="2"><circle cx="12" cy="12" r="5" /><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2" /></svg> },
              { id: "kid", title: "Kidney Disease — UVB Therapy", sub: "CKD · 4 patients × 3 timepoints · Multi-output", color: "#8b5cf6", icon: <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#8b5cf6" strokeWidth="2"><path d="M9 2c0 0-3 4-3 8a6 6 0 0012 0c0-4-3-8-3-8" /><path d="M12 18v4M8 22h8" /></svg> },
            ].map((c) => (
              <div
                key={c.id}
                onClick={() => nav(c.id)}
                style={{ ...css.card, cursor: "pointer", transition: "all 0.2s", marginBottom: 10 }}
                onMouseEnter={(e) => { e.currentTarget.style.borderColor = c.color; e.currentTarget.style.transform = "translateY(-2px)"; }}
                onMouseLeave={(e) => { e.currentTarget.style.borderColor = "#1e293b"; e.currentTarget.style.transform = "translateY(0)"; }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <div style={{ width: 34, height: 34, borderRadius: 8, background: `${c.color}18`, display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>{c.icon}</div>
                  <div>
                    <div style={{ fontSize: 14, fontWeight: 700, fontFamily: "var(--serif)" }}>{c.title}</div>
                    <div style={{ fontSize: 11, color: "#64748b" }}>{c.sub}</div>
                  </div>
                </div>
              </div>
            ))}

            <div style={{ textAlign: "center", marginTop: 32, fontSize: 10.5, color: "#475569", lineHeight: 1.6 }}>
              Models trained on synthetic study-derived datasets. Research & demonstration only.
              <br />
              Not intended for clinical decisions.
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════
            MELANOMA FORM
            ═══════════════════════════════════ */}
        {screen === "mel" && !res && (
          <div>
            <button onClick={() => nav("home")} style={css.btnB}>← Back</button>
            <div style={{ marginTop: 18, marginBottom: 24 }}>
              <h2 style={{ fontFamily: "var(--serif)", fontSize: 21, fontWeight: 700, margin: "0 0 4px" }}>Melanoma Risk Assessment</h2>
              <p style={{ color: "#64748b", fontSize: 12.5, margin: 0 }}>Enter characteristics to estimate relative risk from three study models.</p>
            </div>
            <div style={{ ...css.card, display: "flex", flexDirection: "column", gap: 16 }}>
              <Sec color="#ef4444" l="Demographics" />
              <FR>
                <F l="Age (years)"><input type="number" value={mAge} onChange={(e) => sMA(+e.target.value)} style={css.inp} min={17} max={80} /></F>
                <F l="Biological Sex"><select value={mSex} onChange={(e) => sMS(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="female">Female</option><option value="male">Male</option></select></F>
              </FR>
              <F l="Family History of Melanoma"><select value={mFam} onChange={(e) => sMF(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="no">No</option><option value="yes">Yes</option></select></F>

              <div style={css.sep} />
              <Sec color="#ef4444" l="Phenotype" />
              <FR>
                <F l="Natural Hair Color">
                  <select value={mHair} onChange={(e) => sMH(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}>
                    <option value="black">Black</option><option value="dark_brown">Dark Brown</option><option value="light_brown">Light Brown</option><option value="blond">Blond</option><option value="red">Red</option>
                  </select>
                </F>
                <F l="Eye Color"><select value={mEye} onChange={(e) => sME(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="dark">Dark</option><option value="medium">Medium</option><option value="light">Light</option></select></F>
              </FR>
              <FR>
                <F l="Skin Color (inner arm)"><select value={mSkin} onChange={(e) => sMSk(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="dark_olive">Dark / Olive</option><option value="medium">Medium</option><option value="light">Light / Fair</option></select></F>
                <F l="Tanning Ability"><select value={mTan} onChange={(e) => sMT(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="high">High (tans easily)</option><option value="medium">Medium</option><option value="low">Low (burns easily)</option></select></F>
              </FR>

              <div style={css.sep} />
              <Sec color="#ef4444" l="Nevi & Lesions" />
              <FR>
                <F l="Total Nevi (mole) Count"><input type="number" value={mNevi} onChange={(e) => sMN(+e.target.value)} style={css.inp} min={0} max={200} /></F>
                <F l="Dysplastic Nevi"><select value={mDys} onChange={(e) => sMD(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="none">None</option><option value="one_to_five">1–5</option><option value="six_or_more">6+</option></select></F>
              </FR>
              <F l="Previous Non-Melanoma Skin Cancer"><select value={mPC} onChange={(e) => sMPC(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="no">No</option><option value="yes">Yes</option></select></F>

              <div style={css.sep} />
              <Sec color="#ef4444" l="Sun Exposure History" />
              <FR>
                <F l="Lifetime Blistering Sunburns"><input type="number" value={mSB} onChange={(e) => sMSB(+e.target.value)} style={css.inp} min={0} max={50} /></F>
                <F l="Ambient UV Exposure (J/cm²)"><input type="number" value={mUV} onChange={(e) => sMUV(+e.target.value)} style={css.inp} min={0} max={5} step={0.1} /></F>
              </FR>
              <FR>
                <F l="Ever Used Sunbed / Sunlamp"><select value={mSunbed} onChange={(e) => sMSbd(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="no">No</option><option value="yes">Yes</option></select></F>
                <F l="Ever Used Sunscreen"><select value={mSunscr} onChange={(e) => sMScr(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value="no">No</option><option value="yes">Yes</option></select></F>
              </FR>

              <button onClick={runMel} style={{ ...css.btnP, background: "linear-gradient(135deg,#ef4444,#dc2626)", boxShadow: "0 4px 24px #ef444444", marginTop: 8 }} onMouseEnter={(e) => (e.currentTarget.style.transform = "scale(1.02)")} onMouseLeave={(e) => (e.currentTarget.style.transform = "scale(1)")}>
                Assess Melanoma Risk
              </button>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════
            MELANOMA RESULTS
            ═══════════════════════════════════ */}
        {screen === "mel" && res && (
          <div>
            <button onClick={() => setRes(null)} style={css.btnB}>← Modify Inputs</button>
            <div style={{ marginTop: 18, marginBottom: 24 }}>
              <h2 style={{ fontFamily: "var(--serif)", fontSize: 21, fontWeight: 700, margin: "0 0 4px" }}>Risk Assessment Results</h2>
              <p style={{ color: "#64748b", fontSize: 12.5, margin: 0 }}>Melanoma — 3-Model Ensemble</p>
            </div>
            <div style={css.card}>
              <div style={{ display: "flex", justifyContent: "center", marginBottom: 20 }}>
                <Badge label={`Overall: ${res.cat} Risk`} color={rc(res.cat)} icon={res.cat === "High" ? "⚠" : res.cat === "Moderate" ? "◆" : "✓"} />
              </div>
              <div style={{ display: "flex", justifyContent: "center", marginBottom: 28 }}>
                <RiskRing pct={res.avg * 100} color={rc(res.cat)} />
              </div>

              <div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: 1.5, color: "#64748b", marginBottom: 10 }}>Individual Models</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
                {[
                  { n: "Cho 2005", p: res.pC, s: "n=3,035" },
                  { n: "Holly 1987", p: res.pH, s: "n=260" },
                  { n: "Landi 2001", p: res.pL, s: "n=362" },
                ].map((x) => {
                  const cl = x.p >= 0.55 ? "#ef4444" : x.p >= 0.3 ? "#f59e0b" : "#10b981";
                  return (
                    <div key={x.n} style={{ background: "#0a0f1c", borderRadius: 12, padding: 14, textAlign: "center" }}>
                      <div style={{ fontSize: 11.5, fontWeight: 600, color: "#e2e8f0" }}>{x.n}</div>
                      <div style={{ fontSize: 9.5, color: "#64748b", marginBottom: 8 }}>{x.s}</div>
                      <div style={{ fontSize: 26, fontWeight: 700, fontFamily: "var(--serif)", color: cl }}>
                        <AN value={x.p * 100} suffix="%" />
                      </div>
                      <div style={{ height: 4, background: "#1e293b", borderRadius: 2, marginTop: 6, overflow: "hidden" }}>
                        <div style={{ height: "100%", width: `${Math.min(x.p * 100, 100).toFixed(0)}%`, background: cl, borderRadius: 2, transition: "width 0.9s cubic-bezier(.23,1,.32,1)" }} />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div style={{ marginTop: 22, padding: 14, background: "#ef444408", borderRadius: 10, border: "1px solid #ef444420" }}>
                <div style={{ fontSize: 11.5, fontWeight: 600, color: "#ef4444", marginBottom: 5 }}>Interpretation</div>
                <p style={{ fontSize: 12.5, color: "#94a3b8", margin: 0, lineHeight: 1.7 }}>
                  Ensemble probability: {(res.avg * 100).toFixed(1)}% →{" "}
                  <strong style={{ color: rc(res.cat) }}>{res.cat} risk</strong>.
                  {res.cat === "High" ? " Multiple elevated risk factors detected. Dermatologist consultation recommended." : res.cat === "Moderate" ? " Some risk factors present. Regular self-exams and periodic screenings advised." : " Risk factors within normal ranges. Maintain sun-safe habits and routine checks."}
                  {" "}This is a relative risk estimate, not an absolute probability.
                </p>
              </div>
            </div>
            <div style={{ display: "flex", gap: 12, marginTop: 18 }}>
              <button onClick={() => nav("home")} style={css.btnB}>Home</button>
              <button onClick={() => setRes(null)} style={{ ...css.btnP, width: "auto", padding: "10px 24px", fontSize: 13, background: "linear-gradient(135deg,#ef4444,#dc2626)" }}>Run Another</button>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════
            PHOTO FORM
            ═══════════════════════════════════ */}
        {screen === "photo" && !res && (
          <div>
            <button onClick={() => nav("home")} style={css.btnB}>← Back</button>
            <div style={{ marginTop: 18, marginBottom: 24 }}>
              <h2 style={{ fontFamily: "var(--serif)", fontSize: 21, fontWeight: 700, margin: "0 0 4px" }}>UV Photosynthesis Model</h2>
              <p style={{ color: "#64748b", fontSize: 12.5, margin: 0 }}>Predict vitamin D response to UV exposure in healthy participants.</p>
            </div>
            <div style={{ ...css.card, display: "flex", flexDirection: "column", gap: 16 }}>
              <Sec color="#0ea5e9" l="Demographics" />
              <FR>
                <F l="Age (years)"><input type="number" value={pAge} onChange={(e) => sPA(+e.target.value)} style={css.inp} min={18} max={90} /></F>
                <F l="Sex"><select value={pSex} onChange={(e) => sPS(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option>Female</option><option>Male</option></select></F>
              </FR>
              <FR>
                <F l="Fitzpatrick Skin Type"><select value={pSk} onChange={(e) => sPSk(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}>{["I", "II", "III", "IV", "V", "VI"].map((v) => <option key={v} value={v}>Type {v}</option>)}</select></F>
                <F l="Season"><select value={pSn} onChange={(e) => sPSn(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}>{["Spring", "Summer", "Fall", "Winter"].map((v) => <option key={v}>{v}</option>)}</select></F>
              </FR>
              <div style={css.sep} />
              <Sec color="#0ea5e9" l="Exposure" />
              <FR>
                <F l="UV Index"><input type="number" value={pUV} onChange={(e) => sPUV(+e.target.value)} style={css.inp} min={0} max={12} step={0.1} /></F>
                <F l="Sun Exposure (min/day)"><input type="number" value={pExp} onChange={(e) => sPE(+e.target.value)} style={css.inp} min={0} max={300} /></F>
              </FR>
              <FR>
                <F l="Body Surface Exposed (%)"><input type="number" value={pBSA} onChange={(e) => sPB(+e.target.value)} style={css.inp} min={0} max={100} /></F>
                <F l="Sunscreen SPF"><input type="number" value={pSPF} onChange={(e) => sPSPF(+e.target.value)} style={css.inp} min={0} max={100} /></F>
              </FR>
              <div style={css.sep} />
              <Sec color="#0ea5e9" l="Vitamin D Intake & Baseline" />
              <FR>
                <F l="Supplement (µg/day)"><input type="number" value={pSup} onChange={(e) => sPSup(+e.target.value)} style={css.inp} min={0} max={100} /></F>
                <F l="Dietary Vit D (µg/day)"><input type="number" value={pDiet} onChange={(e) => sPD(+e.target.value)} style={css.inp} min={0} max={50} step={0.1} /></F>
              </FR>
              <F l="Baseline 25(OH)D (nmol/L)"><input type="number" value={pBas} onChange={(e) => sPBas(+e.target.value)} style={css.inp} min={0} max={200} /></F>
              <button onClick={runPhoto} style={{ ...css.btnP, marginTop: 8 }} onMouseEnter={(e) => (e.currentTarget.style.transform = "scale(1.02)")} onMouseLeave={(e) => (e.currentTarget.style.transform = "scale(1)")}>
                Generate Prediction
              </button>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════
            PHOTO RESULTS
            ═══════════════════════════════════ */}
        {screen === "photo" && res && (
          <div>
            <button onClick={() => setRes(null)} style={css.btnB}>← Modify Inputs</button>
            <div style={{ marginTop: 18, marginBottom: 24 }}>
              <h2 style={{ fontFamily: "var(--serif)", fontSize: 21, fontWeight: 700, margin: "0 0 4px" }}>Vitamin D Prediction</h2>
              <p style={{ color: "#64748b", fontSize: 12.5, margin: 0 }}>UV Photosynthesis Response</p>
            </div>
            <div style={css.card}>
              <div style={{ display: "flex", justifyContent: "center", marginBottom: 22 }}>
                <Badge label={`Status: ${res.st}`} color={res.st === "Sufficient" ? "#10b981" : "#f59e0b"} icon={res.st === "Sufficient" ? "✓" : "⚠"} />
              </div>
              <div style={{ display: "flex", gap: 28, flexWrap: "wrap", marginBottom: 22 }}>
                <Gauge value={res.pred} min={0} max={150} label="Predicted 25(OH)D" unit="nmol/L" color={res.pred >= 50 ? "#10b981" : res.pred >= 30 ? "#f59e0b" : "#ef4444"} refR="≥50 sufficient" />
                <Gauge value={res.ch} min={-10} max={15} label="Predicted Δ Change" unit="nmol/L" color={res.ch >= 0 ? "#0ea5e9" : "#f59e0b"} refR="Positive = synthesis" />
              </div>
              <div style={{ background: "#0a0f1c", borderRadius: 12, padding: 18 }}>
                <div style={{ fontSize: 10.5, textTransform: "uppercase", letterSpacing: 1.2, color: "#64748b", marginBottom: 8 }}>Sufficiency Probability</div>
                <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
                  <div style={{ flex: 1, height: 8, background: "#1e293b", borderRadius: 4, overflow: "hidden" }}>
                    <div style={{ height: "100%", width: `${(res.prob * 100).toFixed(0)}%`, background: res.prob >= 0.5 ? "linear-gradient(90deg,#059669,#10b981)" : "linear-gradient(90deg,#d97706,#f59e0b)", borderRadius: 4, transition: "width 0.9s cubic-bezier(.23,1,.32,1)" }} />
                  </div>
                  <div style={{ fontSize: 20, fontWeight: 700, fontFamily: "var(--serif)", color: res.prob >= 0.5 ? "#10b981" : "#f59e0b", minWidth: 55, textAlign: "right" }}>
                    <AN value={res.prob * 100} suffix="%" />
                  </div>
                </div>
              </div>
            </div>
            <div style={{ display: "flex", gap: 12, marginTop: 18 }}>
              <button onClick={() => nav("home")} style={css.btnB}>Home</button>
              <button onClick={() => setRes(null)} style={{ ...css.btnP, width: "auto", padding: "10px 24px", fontSize: 13 }}>Run Another</button>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════
            KIDNEY FORM
            ═══════════════════════════════════ */}
        {screen === "kid" && !res && (
          <div>
            <button onClick={() => nav("home")} style={css.btnB}>← Back</button>
            <div style={{ marginTop: 18, marginBottom: 24 }}>
              <h2 style={{ fontFamily: "var(--serif)", fontSize: 21, fontWeight: 700, margin: "0 0 4px" }}>Kidney Disease — UVB Therapy</h2>
              <p style={{ color: "#64748b", fontSize: 12.5, margin: 0 }}>Predict multi-outcome response in CKD patients.</p>
            </div>
            <div style={{ ...css.card, display: "flex", flexDirection: "column", gap: 16 }}>
              <Sec color="#8b5cf6" l="Patient Demographics" />
              <FR>
                <F l="Age (years)"><input type="number" value={kAge} onChange={(e) => sKA(+e.target.value)} style={css.inp} min={40} max={85} /></F>
                <F l="Sex"><select value={kSex} onChange={(e) => sKS(e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option>Male</option><option>Female</option></select></F>
              </FR>
              <div style={css.sep} />
              <Sec color="#8b5cf6" l="UVB Treatment" />
              <FR>
                <F l="Timepoint"><select value={kWk} onChange={(e) => sKW(+e.target.value)} style={{ ...css.inp, cursor: "pointer" }}><option value={0}>Week 0 (Baseline)</option><option value={8}>Week 8</option><option value={14}>Week 14</option></select></F>
                <F l="Cumulative UVB Dose (mJ/cm²)"><input type="number" value={kDs} onChange={(e) => sKD(+e.target.value)} style={css.inp} min={0} max={1500} /></F>
              </FR>
              <div style={{ background: "#8b5cf608", border: "1px solid #8b5cf620", borderRadius: 10, padding: 12 }}>
                <div style={{ fontSize: 10.5, color: "#8b5cf6", fontWeight: 600, marginBottom: 3 }}>Reference Doses</div>
                <div style={{ fontSize: 11.5, color: "#94a3b8" }}>Wk 0: 0 · Wk 8: ~315 · Wk 14: ~897 mJ/cm²</div>
              </div>
              <button onClick={runKid} style={{ ...css.btnP, background: "linear-gradient(135deg,#8b5cf6,#6366f1)", boxShadow: "0 4px 24px #8b5cf644", marginTop: 8 }} onMouseEnter={(e) => (e.currentTarget.style.transform = "scale(1.02)")} onMouseLeave={(e) => (e.currentTarget.style.transform = "scale(1)")}>
                Generate Prediction
              </button>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════
            KIDNEY RESULTS
            ═══════════════════════════════════ */}
        {screen === "kid" && res && (
          <div>
            <button onClick={() => setRes(null)} style={css.btnB}>← Modify Inputs</button>
            <div style={{ marginTop: 18, marginBottom: 24 }}>
              <h2 style={{ fontFamily: "var(--serif)", fontSize: 21, fontWeight: 700, margin: "0 0 4px" }}>UVB Response Prediction</h2>
              <p style={{ color: "#64748b", fontSize: 12.5, margin: 0 }}>Kidney Disease — Multi-Outcome</p>
            </div>
            <div style={css.card}>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }}>
                <Gauge value={Math.max(0, res.v25)} min={0} max={120} label="25(OH)D" unit="ng/mL" color="#0ea5e9" refR="30–100 ng/mL" />
                <Gauge value={Math.max(0, res.v125)} min={0} max={40} label="1,25(OH)₂D" unit="pg/mL" color="#10b981" refR="15–60 pg/mL" />
                <Gauge value={Math.max(0, res.ipth)} min={0} max={20} label="iPTH" unit="pmol/L" color="#f59e0b" refR="1.6–6.9 pmol/L" />
                <Gauge value={Math.max(80, res.sbp)} min={80} max={160} label="Systolic BP" unit="mmHg" color="#ef4444" refR="<120 mmHg" />
              </div>
              <div style={{ marginTop: 22, padding: 14, background: "#8b5cf608", borderRadius: 10, border: "1px solid #8b5cf620" }}>
                <div style={{ fontSize: 11.5, fontWeight: 600, color: "#8b5cf6", marginBottom: 5 }}>Interpretation</div>
                <p style={{ fontSize: 12.5, color: "#94a3b8", margin: 0, lineHeight: 1.7 }}>
                  At {kWk === 0 ? "baseline" : `week ${kWk}`} with {kDs} mJ/cm² UVB: 25(OH)D = {Math.max(0, res.v25).toFixed(1)} ng/mL, 1,25(OH)₂D = {Math.max(0, res.v125).toFixed(1)} pg/mL, iPTH = {Math.max(0, res.ipth).toFixed(1)} pmol/L, SBP = {Math.max(80, res.sbp).toFixed(0)} mmHg.
                </p>
              </div>
            </div>
            <div style={{ display: "flex", gap: 12, marginTop: 18 }}>
              <button onClick={() => nav("home")} style={css.btnB}>Home</button>
              <button onClick={() => setRes(null)} style={{ ...css.btnP, width: "auto", padding: "10px 24px", fontSize: 13, background: "linear-gradient(135deg,#8b5cf6,#6366f1)" }}>Run Another</button>
            </div>
          </div>
        )}

        <div style={{ textAlign: "center", marginTop: 44, paddingTop: 20, borderTop: "1px solid #1e293b", fontSize: 10, color: "#334155" }}>
          Dermatology & Vitamin D Prediction Engine · scikit-learn · Research use only
        </div>
      </div>
    </div>
  );
}
