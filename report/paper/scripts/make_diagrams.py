"""Generate FigGenie-compliant print-pt SVG diagrams and export searchable Type0 vector PDFs via headless Chrome."""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

FIGDIR = Path(__file__).resolve().parents[1] / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
FONT_DIR = Path("/tmp/figgenie-skill/skills/figgenie-paper-diagram/assets/fonts")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Harmonized Tol + FigGenie muted academic palette
INK = "#17354A"
TEXT = "#1A2530"
SUB = "#3D4F5C"
BLUE = "#0077BB"
BLUE_BG = "#F2F7FB"
BLUE_CHIP = "#DCEEFB"
CYAN_CHIP = "#E4F6FD"
TEAL = "#009988"
TEAL_DK = "#006C70"
TEAL_BG = "#EAF6F4"
ORANGE = "#EE7733"
ORANGE_DK = "#A84A00"
ORANGE_BG = "#FEF8F2"
AMBER_BG = "#FFF8E6"
RED = "#CC3311"
RED_DK = "#991F0C"
RED_BG = "#FDEEEB"
BORDER_GREY = "#7A8690"
CARD_BG = "#F9FBFC"
MUTED = "#E2E8F0"

FONT_STACK = "'Arimo', Helvetica, Arial, sans-serif"


def sub(base: str, idx: str, sz: float = 5.1) -> str:
    return f'{base}<tspan dy="1.7" font-size="{sz}">{idx}</tspan><tspan dy="-1.7">&#8203;</tspan>'


def sup(base: str, idx: str, sz: float = 5.3) -> str:
    return f'{base}<tspan dy="-2.0" font-size="{sz}">{idx}</tspan><tspan dy="2.0">&#8203;</tspan>'


def _font_css() -> str:
    """Embed FigGenie's bundled TrueType Arimo (Helvetica-metric) faces as data URIs for Type0 PDF output."""
    rules = []
    mapping = [
        ("Arimo", "normal", "normal", "Arimo-Regular.ttf"),
        ("Arimo", "bold", "normal", "Arimo-Bold.ttf"),
        ("Arimo", "normal", "italic", "Arimo-Italic.ttf"),
    ]
    for fam, weight, style, fname in mapping:
        fpath = FONT_DIR / fname
        if fpath.exists():
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            rules.append(
                f"@font-face{{font-family:'{fam}';font-weight:{weight};font-style:{style};"
                f"src:url(data:font/ttf;base64,{b64}) format('truetype');}}"
            )
    return "\n".join(rules)


def export_svg_to_pdf(svg_text: str, svg_path: Path, pdf_path: Path, w_pt: float, h_pt: float) -> None:
    svg_path.write_text(svg_text, encoding="utf-8")
    css = _font_css()
    html = (
        f"<!doctype html><html><head><meta charset='utf-8'><style>"
        f"@page{{size:{w_pt}pt {h_pt}pt;margin:0}}"
        f"html,body{{margin:0;padding:0;background:#ffffff}}"
        f"svg{{display:block;width:{w_pt}pt;height:{h_pt}pt}}"
        f"{css}</style></head><body>{svg_text}</body></html>"
    )
    tmp_html = Path("/tmp/figgenie-test") / f"{svg_path.stem}.html"
    tmp_html.parent.mkdir(parents=True, exist_ok=True)
    tmp_html.write_text(html, encoding="utf-8")
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--user-data-dir=/tmp/figgenie-chrome-profile",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        str(tmp_html),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF export failed for {svg_path.name}: {res.stderr}")


def _defs() -> str:
    return f"""  <defs>
    <marker id="arr-ink" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{INK}"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{BLUE}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{TEAL}"/>
    </marker>
    <marker id="arr-orange" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{ORANGE}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0.5 1 L 7 4 L 0.5 7 z" fill="{RED}"/>
    </marker>
  </defs>"""


def build_fig1() -> tuple[str, float, float]:
    """Fig 1: Cross-Platform System Architecture, Unified-RAM Cliff, and Asymmetric Metering Boundaries."""
    W, H = 504, 244
    # RAM bar geometry: x=416..488 (w=72), full scale = 7.4 GiB
    rx0, rw = 416, 72
    def ram_x(used_gib: float) -> float:
        return rx0 + rw * (used_gib / 7.4)
    cliff_x = ram_x(7.4 - 0.700 / 1.024)

    ET = sub("E", "T")
    eP = sub("e", "P")
    eL = sub("e", "L")
    Nbe = sub("N", "be")
    Tj = sub("T", "j")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT_STACK}">
{_defs()}
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ZONE 1: OFFLINE PERSONALIZATION HOST (FRIGG) -->
  <g data-kind="container" id="zone-frigg">
    <rect x="4" y="4" width="154" height="200" rx="5" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="1.05"/>
    <text x="12" y="16.5" font-size="8.2" font-weight="bold" fill="{INK}">1. Offline Personalization</text>
    <text x="12" y="26.0" font-size="6.8" fill="{SUB}">Frigg Host · RTX PRO 6000 (BF16)</text>
  </g>

  <!-- ZONE 2: EMBEDDED EDGE TARGET (JETSON ORIN NANO) -->
  <g data-kind="container" id="zone-jetson">
    <rect x="186" y="4" width="314" height="200" rx="5" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="1.05"/>
    <text x="194" y="16.5" font-size="8.2" font-weight="bold" fill="{INK}">2. Closed-Loop Edge Agent — Jetson Orin Nano 8 GB</text>
    <text x="194" y="26.0" font-size="6.8" fill="#5E4634">15 W nvpmodel · 624.75 MHz SM87 GPU Cap · 7.4 GiB Unified RAM</text>
  </g>

  <!-- Card 1A: Prompt Screening -->
  <g data-kind="node" id="node-prompt">
    <rect x="12" y="34" width="138" height="44" rx="3.5" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.9"/>
    <text x="81" y="46" text-anchor="middle" font-size="7.4" font-weight="bold" fill="{TEXT}">Prompt Screening (Val)</text>
    <text x="81" y="57" text-anchor="middle" font-size="6.7" fill="{SUB}">14 ablations × 2 sizes (5,600 runs)</text>
    <text x="81" y="68" text-anchor="middle" font-size="6.8" font-weight="bold" fill="{TEAL_DK}">Freezes unified Neither prompt</text>
  </g>

  <!-- Card 1B: LoRA SFT + Quantize -->
  <g data-kind="node" id="node-lora">
    <rect x="12" y="86" width="138" height="63" rx="3.5" fill="#FFFFFF" stroke="{BLUE}" stroke-width="0.9"/>
    <text x="81" y="97.5" text-anchor="middle" font-size="7.3" font-weight="bold" fill="{TEXT}">LoRA SFT (r=16, 1,600 convs)</text>
    <text x="81" y="108" text-anchor="middle" font-size="6.7" fill="{SUB}">Standard / Branch / Balanced</text>
    <text x="81" y="118.5" text-anchor="middle" font-size="6.7" fill="{SUB}">BF16 merge, then quantize</text>
    <rect x="18" y="125" width="60" height="17" rx="2.5" fill="{CYAN_CHIP}" stroke="{BLUE}" stroke-width="0.75"/>
    <text x="48" y="136" text-anchor="middle" font-size="6.7" font-weight="bold" fill="{INK}">Q4_K_M (4b)</text>
    <rect x="84" y="125" width="60" height="17" rx="2.5" fill="{BLUE_CHIP}" stroke="{BLUE}" stroke-width="0.75"/>
    <text x="114" y="136" text-anchor="middle" font-size="6.7" font-weight="bold" fill="{INK}">Q8_0 (8b)</text>
  </g>

  <!-- Metering A: Workstation GPU-Only -->
  <g data-kind="node" id="node-meter-a">
    <rect x="12" y="158" width="138" height="39" rx="3.5" fill="{RED_BG}" stroke="{RED}" stroke-width="0.95" stroke-dasharray="3.5 2"/>
    <text x="81" y="170" text-anchor="middle" font-size="7.1" font-weight="bold" fill="{RED_DK}">Metering A: ~2 Hz nvidia-smi</text>
    <text x="81" y="180.5" text-anchor="middle" font-size="6.8" font-weight="bold" fill="{TEXT}">GPU-only {ET} (372–977 kJ)</text>
    <text x="81" y="191.0" text-anchor="middle" font-size="6.5" fill="{SUB}">incl. idle+prep; excl. host</text>
  </g>

  <!-- Local Inference Server -->
  <g data-kind="node" id="node-server">
    <rect x="196" y="34" width="208" height="41" rx="3.5" fill="#FFFFFF" stroke="{ORANGE}" stroke-width="0.95"/>
    <text x="300" y="44.8" text-anchor="middle" font-size="7.3" font-weight="bold" fill="{TEXT}">llama.cpp b671865 (Qwen3 0.6B / 1.7B / 4B)</text>
    <text x="300" y="54.5" text-anchor="middle" font-size="6.5" fill="{SUB}">-ngl 99 · -np 1 · -fa on · FP16 KV · --cache-ram 0</text>
    <rect x="202" y="58.8" width="196" height="12.8" rx="2.5" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.75"/>
    <text x="300" y="67.6" text-anchor="middle" font-size="6.4" font-weight="bold" fill="{TEAL_DK}">In-Slot KV Prefix Cache (pilot: 91.8–95.6% cut)</text>
  </g>

  <!-- TRANSFER ARROWS ON TOP OF CONTAINERS: FRIGG -> JETSON -->
  <g data-kind="edge" id="edge-transfer">
    <!-- Prompt -> Server -->
    <line x1="150" y1="53" x2="194.5" y2="53" stroke="{TEAL}" stroke-width="1.15" marker-end="url(#arr-teal)"/>
    <!-- GGUF -> Server (routed cleanly up between zones) -->
    <path d="M 150 112 L 172 112 L 172 64 L 194.5 64" fill="none" stroke="{BLUE}" stroke-width="1.15" marker-end="url(#arr-blue)"/>
    <rect x="160" y="75" width="24" height="22" rx="2.5" fill="#FFFFFF" stroke="{BORDER_GREY}" stroke-width="0.65"/>
    <text x="172" y="84.5" text-anchor="middle" font-size="6.4" font-weight="bold" fill="{INK}">SHA</text>
    <text x="172" y="93.0" text-anchor="middle" font-size="6.4" fill="{SUB}">256</text>
  </g>

  <!-- Step 1: Turn-1 Call -->
  <g data-kind="node" id="node-step1">
    <rect x="196" y="95" width="74" height="27" rx="3" fill="#FFFFFF" stroke="{INK}" stroke-width="0.85"/>
    <circle cx="204" cy="102" r="5" fill="{INK}"/>
    <text x="204" y="104.3" text-anchor="middle" font-size="6.5" font-weight="bold" fill="#FFFFFF">1</text>
    <text x="237" y="105" text-anchor="middle" font-size="7.0" font-weight="bold" fill="{TEXT}">Turn-1 Call</text>
    <text x="233" y="116" text-anchor="middle" font-size="6.5" fill="{SUB}">Tool or 0-call</text>
  </g>

  <!-- Step 2: Read-Only Executor -->
  <g data-kind="node" id="node-step2">
    <rect x="282" y="95" width="122" height="27" rx="3" fill="#FFFFFF" stroke="{INK}" stroke-width="0.85"/>
    <circle cx="290" cy="102" r="5" fill="{INK}"/>
    <text x="290" y="104.3" text-anchor="middle" font-size="6.5" font-weight="bold" fill="#FFFFFF">2</text>
    <text x="347" y="105" text-anchor="middle" font-size="7.0" font-weight="bold" fill="{TEXT}">Read-Only Executor</text>
    <text x="343" y="116" text-anchor="middle" font-size="6.5" fill="{SUB}">Replay (14.8k) | Live (180)</text>
  </g>

  <!-- Step 3: Conditional Follow-Up -->
  <g data-kind="node" id="node-step3">
    <rect x="196" y="131" width="96" height="25" rx="3" fill="{AMBER_BG}" stroke="{ORANGE}" stroke-width="0.85"/>
    <circle cx="204" cy="138" r="5" fill="{ORANGE}"/>
    <text x="204" y="140.3" text-anchor="middle" font-size="6.5" font-weight="bold" fill="#FFFFFF">3</text>
    <text x="249" y="141" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{ORANGE_DK}">Cond. Follow-Up</text>
    <text x="244" y="151.5" text-anchor="middle" font-size="6.5" fill="{SUB}">If met: Turn 2 (≤6)</text>
  </g>

  <!-- Step 4: Grounded JSON -->
  <g data-kind="node" id="node-step4">
    <rect x="302" y="131" width="102" height="25" rx="3" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.85"/>
    <circle cx="310" cy="138" r="5" fill="{TEAL}"/>
    <text x="310" y="140.3" text-anchor="middle" font-size="6.5" font-weight="bold" fill="#FFFFFF">4</text>
    <text x="357" y="141" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{TEAL_DK}">JSON Diagnosis</text>
    <text x="353" y="151.5" text-anchor="middle" font-size="6.2" fill="{SUB}">status, action, E-IDs, sum.</text>
  </g>

  <!-- Agent Loop Orthogonal Connectors -->
  <g data-kind="edge" id="edge-agent-loop">
    <!-- Server -> Step 1 -->
    <line x1="233" y1="75" x2="233" y2="93.5" stroke="{INK}" stroke-width="1.0" marker-end="url(#arr-ink)"/>
    <!-- Step 1 -> Step 2 -->
    <line x1="270" y1="108.5" x2="280.5" y2="108.5" stroke="{INK}" stroke-width="1.0" marker-end="url(#arr-ink)"/>
    <!-- Step 2 -> Split to Step 3 (Yes) & Step 4 (No) -->
    <path d="M 326 122 L 326 126.5 L 254 126.5 L 254 129.5" fill="none" stroke="{ORANGE}" stroke-width="0.95" marker-end="url(#arr-orange)"/>
    <path d="M 353 122 L 353 129.5" fill="none" stroke="{TEAL}" stroke-width="0.95" marker-end="url(#arr-teal)"/>
    <!-- Step 3 -> Feedback up to Server along inner left rail x=191 -->
    <path d="M 196 143.5 L 191 143.5 L 191 71 L 194.5 71" fill="none" stroke="{ORANGE}" stroke-width="0.95" marker-end="url(#arr-orange)"/>
    <!-- Crimson Self-Interference Arc: fully unobstructed arrow at x=394 + clean pill to its left -->
    <line x1="394" y1="75" x2="394" y2="93.5" stroke="{RED}" stroke-width="1.15" stroke-dasharray="2.5 1.8" marker-end="url(#arr-red)"/>
    <rect x="247" y="79" width="142" height="12" rx="2" fill="{RED_BG}" stroke="{RED}" stroke-width="0.6"/>
    <text x="318" y="87.4" text-anchor="middle" font-size="6.3" font-weight="bold" fill="{RED_DK}">Post-CUDA load on sysfs (Observer Effect)</text>
  </g>

  <!-- Right Panel: 7.4 GiB Unified-RAM Cliff -->
  <g data-kind="node" id="node-ram">
    <rect x="410" y="34" width="84" height="122" rx="3.5" fill="#FFFFFF" stroke="{BORDER_GREY}" stroke-width="0.85"/>
    <text x="452" y="45" text-anchor="middle" font-size="7.0" font-weight="bold" fill="{INK}">7.4 GiB Unified RAM</text>
    <text x="452" y="54" text-anchor="middle" font-size="6.1" fill="{SUB}">8-bit Min MemAvailable</text>

    <!-- 0.6B 8b: 4,633 MiB active min free -->
    <text x="416" y="67.5" font-size="6.5" font-weight="bold" fill="{TEXT}">0.6B 8b</text>
    <text x="488" y="67.5" text-anchor="end" font-size="6.1" font-weight="bold" fill="{TEAL_DK}">4,633 MiB</text>
    <rect x="{rx0}" y="70.5" width="{rw}" height="10" rx="1.5" fill="{TEAL}" stroke="{INK}" stroke-width="0.5"/>
    <rect x="{rx0}" y="70.5" width="{ram_x(2.86)-rx0:.1f}" height="10" rx="1.5" fill="{MUTED}" stroke="{INK}" stroke-width="0.5"/>
    <line x1="{cliff_x:.1f}" y1="69.5" x2="{cliff_x:.1f}" y2="81.5" stroke="{RED}" stroke-width="1.05" stroke-dasharray="2.0 1.4"/>

    <!-- 1.7B 8b: 3,163 MiB active min free -->
    <text x="416" y="93.5" font-size="6.5" font-weight="bold" fill="{TEXT}">1.7B 8b</text>
    <text x="488" y="93.5" text-anchor="end" font-size="6.1" font-weight="bold" fill="{ORANGE_DK}">3,163 MiB</text>
    <rect x="{rx0}" y="96.5" width="{rw}" height="10" rx="1.5" fill="{ORANGE}" stroke="{INK}" stroke-width="0.5"/>
    <rect x="{rx0}" y="96.5" width="{ram_x(4.31)-rx0:.1f}" height="10" rx="1.5" fill="{MUTED}" stroke="{INK}" stroke-width="0.5"/>
    <line x1="{cliff_x:.1f}" y1="95.5" x2="{cliff_x:.1f}" y2="107.5" stroke="{RED}" stroke-width="1.05" stroke-dasharray="2.0 1.4"/>

    <!-- 4B 8b: 710 MiB active min free -->
    <text x="416" y="119.5" font-size="6.5" font-weight="bold" fill="{TEXT}">4B 8b</text>
    <text x="488" y="119.5" text-anchor="end" font-size="6.1" font-weight="bold" fill="{RED_DK}">710 MiB</text>
    <rect x="{rx0}" y="122.5" width="{rw}" height="10" rx="1.5" fill="{RED}" stroke="{INK}" stroke-width="0.5"/>
    <rect x="{rx0}" y="122.5" width="{ram_x(6.71)-rx0:.1f}" height="10" rx="1.5" fill="{MUTED}" stroke="{INK}" stroke-width="0.5"/>
    <line x1="{cliff_x:.1f}" y1="121.5" x2="{cliff_x:.1f}" y2="136.0" stroke="{RED}" stroke-width="1.1" stroke-dasharray="2.0 1.4"/>

    <text x="452" y="144.5" text-anchor="middle" font-size="6.5" font-weight="bold" fill="{RED_DK}">700 MiB guard cliff</text>
    <text x="452" y="152.5" text-anchor="middle" font-size="6.1" fill="{SUB}">(Grey = OS+weights+KV)</text>
  </g>

  <!-- Metering B: Jetson Whole-Module INA3221 -->
  <g data-kind="node" id="node-meter-b">
    <rect x="196" y="162" width="184" height="36" rx="3.5" fill="{RED_BG}" stroke="{RED}" stroke-width="0.95" stroke-dasharray="3.5 2"/>
    <text x="288" y="173" text-anchor="middle" font-size="7.1" font-weight="bold" fill="{RED_DK}">Metering B: ~102 ms INA3221 VDD_IN</text>
    <text x="288" y="183.5" text-anchor="middle" font-size="6.6" font-weight="bold" fill="{TEXT}">Whole-module {eP}, {eL} (~4.64 W idle floor)</text>
    <text x="288" y="193.5" text-anchor="middle" font-size="6.5" fill="{SUB}">39–50% static floor; excl. load &amp; pauses</text>
  </g>

  <!-- Hardware Safety Guard -->
  <g data-kind="node" id="node-guard">
    <rect x="386" y="162" width="108" height="36" rx="3.5" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.85"/>
    <text x="440" y="173" text-anchor="middle" font-size="7.1" font-weight="bold" fill="{TEAL_DK}">Hardware Guard</text>
    <text x="440" y="183.5" text-anchor="middle" font-size="6.5" fill="{TEXT}">{Tj} &lt; 70/67°C · OC = 0</text>
    <text x="440" y="193.5" text-anchor="middle" font-size="6.5" fill="{SUB}">62/56°C pace · fan &gt; 0</text>
  </g>

  <!-- BOTTOM ECONOMIC BRIDGE -->
  <g data-kind="edge" id="edge-bridge-in">
    <line x1="81" y1="197" x2="81" y2="211.5" stroke="{RED}" stroke-width="1.05" stroke-dasharray="3 1.8" marker-end="url(#arr-red)"/>
    <line x1="288" y1="198" x2="288" y2="211.5" stroke="{RED}" stroke-width="1.05" stroke-dasharray="3 1.8" marker-end="url(#arr-red)"/>
  </g>
  <g data-kind="node" id="node-bridge">
    <rect x="4" y="213" width="496" height="27" rx="4" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="1.0"/>
    <text x="252" y="224.5" text-anchor="middle" font-size="7.5" font-weight="bold" fill="{INK}">Cross-Platform Break-Even Bridge:   {Nbe} = ⌈ {ET} / ({eP} − {eL}) ⌉   (Asymmetric Boundaries Disclosed)</text>
    <text x="252" y="235.5" text-anchor="middle" font-size="6.6" fill="{TEAL_DK}">GPU-only training energy {ET} (Metering A) vs. whole-module inference savings {eP} − {eL} (Metering B): same-size vs. cross-size replacement</text>
  </g>
</svg>"""
    return svg, W, H


def build_fig2() -> tuple[str, float, float]:
    """Fig 2: (a) Post-Observation Logit-Margin Collapse under Q4_K_M; (b) Controlled SFT Refinements."""
    W, H = 504, 178
    bx0 = 52
    scale = 31.8
    w_bf16 = 4.14 * scale
    w_q4 = 0.41 * scale
    tstar = sup("t", "*")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT_STACK}">
{_defs()}
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- PANEL (a): POST-OBSERVATION BRANCH COLLAPSE -->
  <g data-kind="container" id="panel-a">
    <rect x="4" y="4" width="268" height="170" rx="4.5" fill="{CARD_BG}" stroke="{BORDER_GREY}" stroke-width="0.9"/>
    <text x="12" y="16.5" font-size="7.9" font-weight="bold" fill="{INK}">(a) Post-Observation Branch Collapse (1.7B Std LoRA, n=50)</text>
  </g>

  <!-- Worked trace chips -->
  <g data-kind="node" id="chip-t1">
    <rect x="12" y="24" width="76" height="27" rx="3" fill="#FFFFFF" stroke="{BLUE}" stroke-width="0.85"/>
    <text x="50" y="34.5" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{INK}">Turn-1 Call</text>
    <text x="50" y="45" text-anchor="middle" font-size="6.5" fill="{SUB}">get_jetson_status()</text>
  </g>
  <line x1="88" y1="37.5" x2="96.5" y2="37.5" stroke="{INK}" stroke-width="0.95" marker-end="url(#arr-ink)"/>

  <g data-kind="node" id="chip-obs">
    <rect x="98" y="24" width="88" height="27" rx="3" fill="{AMBER_BG}" stroke="{ORANGE}" stroke-width="0.85"/>
    <text x="142" y="34.5" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{ORANGE_DK}">E001 Observation</text>
    <text x="142" y="45" text-anchor="middle" font-size="6.5" fill="{TEXT}">load_1m = 4.01 (≥ 4.0)</text>
  </g>
  <line x1="186" y1="37.5" x2="194.5" y2="37.5" stroke="{INK}" stroke-width="0.95" marker-end="url(#arr-ink)"/>

  <g data-kind="node" id="chip-tstar">
    <rect x="196" y="24" width="68" height="27" rx="3" fill="{RED_BG}" stroke="{RED}" stroke-width="0.85"/>
    <text x="230" y="35.0" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{RED_DK}">Branch {tstar}</text>
    <text x="230" y="45.2" text-anchor="middle" font-size="6.5" fill="{TEXT}">Call vs. Stop</text>
  </g>

  <!-- Vertical arrow from t* to margin bars -->
  <path d="M 230 51 L 230 59 L 138 59 L 138 66.8" fill="none" stroke="{RED}" stroke-width="0.95" marker-end="url(#arr-red)"/>

  <!-- Margin Bars Block -->
  <g data-kind="node" id="node-margins">
    <rect x="12" y="68" width="252" height="63" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.75"/>
    <text x="138" y="79" text-anchor="middle" font-size="6.7" font-weight="bold" fill="{INK}">Median Log-Prob Margin: log P(&lt;tool_call&gt;) − log P({{&quot;...)</text>
    <line x1="{bx0}" y1="84" x2="{bx0}" y2="125" stroke="{INK}" stroke-width="0.9"/>

    <!-- BF16 Bar -->
    <text x="48" y="96.5" text-anchor="end" font-size="6.8" font-weight="bold" fill="{TEXT}">BF16</text>
    <rect x="{bx0}" y="87" width="{w_bf16:.1f}" height="14" rx="2" fill="{TEAL}" stroke="{INK}" stroke-width="0.6"/>
    <text x="{bx0 + w_bf16 - 5:.1f}" y="96.5" text-anchor="end" font-size="7.1" font-weight="bold" fill="#FFFFFF">+4.14</text>
    <text x="{bx0 + w_bf16 + 5:.1f}" y="96.5" font-size="6.6" font-weight="bold" fill="{TEAL_DK}">3/50 stops</text>

    <!-- 4-bit Q4_K_M Bar -->
    <text x="48" y="116.5" text-anchor="end" font-size="6.8" font-weight="bold" fill="{TEXT}">4-bit</text>
    <rect x="{bx0}" y="107" width="{w_q4:.1f}" height="14" rx="2" fill="{RED}" stroke="{INK}" stroke-width="0.6"/>
    <text x="{bx0 + w_q4 + 4:.1f}" y="116.5" font-size="7.1" font-weight="bold" fill="{RED_DK}">+0.41</text>
    <text x="{bx0 + w_q4 + 26:.1f}" y="116.5" font-size="6.5" font-weight="bold" fill="{RED_DK}">— 21/50 stops (18/50 flipped, 0 rev.)</text>
  </g>

  <!-- Bottom Scope / Observational Association Callout -->
  <g data-kind="node" id="node-dual">
    <rect x="12" y="137" width="252" height="30" rx="3" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="0.8"/>
    <text x="138" y="148.5" text-anchor="middle" font-size="6.8" font-weight="bold" fill="{ORANGE_DK}">Probe Scope &amp; Observational Note</text>
    <text x="138" y="159.5" text-anchor="middle" font-size="6.4" fill="{TEXT}">Probed on 1.7B Std LoRA only; Prompt 4b sweep drop is an association only</text>
  </g>

  <!-- PANEL (b): CONTROLLED SFT REFINEMENTS -->
  <g data-kind="container" id="panel-b">
    <rect x="280" y="4" width="220" height="170" rx="4.5" fill="{CARD_BG}" stroke="{BORDER_GREY}" stroke-width="0.9"/>
    <text x="288" y="16.5" font-size="7.9" font-weight="bold" fill="{INK}">(b) Controlled SFT Refinements (1,600 Convs)</text>
  </g>

  <!-- Step 1: Standard LoRA -->
  <g data-kind="node" id="sft-std">
    <rect x="288" y="24" width="204" height="34" rx="3.5" fill="#FFFFFF" stroke="{BORDER_GREY}" stroke-width="0.85"/>
    <rect x="293" y="29" width="46" height="24" rx="2.5" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="0.75"/>
    <text x="316" y="43.5" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{INK}">Standard</text>
    <text x="345" y="37.5" font-size="6.5" font-weight="bold" fill="{TEXT}">w = 2.0 on tool/arg/status/action vals</text>
    <text x="345" y="49.0" font-size="6.6" fill="{SUB}">1.7B 4b: 54% cond. · 81.0% strict</text>
  </g>
  <line x1="390" y1="58" x2="390" y2="66.5" stroke="{BLUE}" stroke-width="1.05" marker-end="url(#arr-blue)"/>

  <!-- Step 2: Branch LoRA -->
  <g data-kind="node" id="sft-br">
    <rect x="288" y="68" width="204" height="34" rx="3.5" fill="#FFFFFF" stroke="{BLUE}" stroke-width="0.9"/>
    <rect x="293" y="73" width="46" height="24" rx="2.5" fill="{BLUE_CHIP}" stroke="{BLUE}" stroke-width="0.8"/>
    <text x="316" y="87.5" text-anchor="middle" font-size="6.9" font-weight="bold" fill="{INK}">Branch</text>
    <text x="345" y="81.5" font-size="6.5" font-weight="bold" fill="{TEXT}">200 stop/cont. pairs + w = 3.0 on {tstar}</text>
    <text x="345" y="93.0" font-size="6.3" fill="{BLUE}">1.7B 8b: 89.25% main · 72/100 pairs</text>
  </g>
  <line x1="390" y1="102" x2="390" y2="110.5" stroke="{TEAL}" stroke-width="1.05" marker-end="url(#arr-teal)"/>

  <!-- Step 3: Balanced LoRA -->
  <g data-kind="node" id="sft-bal">
    <rect x="288" y="112" width="204" height="36" rx="3.5" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.95"/>
    <rect x="293" y="117" width="46" height="26" rx="2.5" fill="{TEAL}" stroke="{TEAL_DK}" stroke-width="0.7"/>
    <text x="316" y="132.5" text-anchor="middle" font-size="6.9" font-weight="bold" fill="#FFFFFF">Balanced</text>
    <text x="345" y="126.0" font-size="6.5" font-weight="bold" fill="{INK}">Regen. 200 pairs + 410 clean sum.</text>
    <text x="345" y="137.5" font-size="6.2" font-weight="bold" fill="{TEAL_DK}">1.7B 8b: 93.75% main · 23→2 sum.-only</text>
  </g>

  <!-- Caveat strip -->
  <text x="390" y="160.5" text-anchor="middle" font-size="6.5" font-weight="bold" fill="{RED_DK}">Near-threshold caveat: weak 14.9% vs. 15.0–15.1%</text>
  <text x="390" y="169.5" text-anchor="middle" font-size="6.4" fill="{SUB}">RSS discrimination across 0.6B–4B LoRA (Sec. 5.4, Table 7).</text>
</svg>"""
    return svg, W, H


def build_fig8() -> tuple[str, float, float]:
    """Fig 8 (Single-Column): Live Shared-GPU Observer Effect Timing Trace on Jetson Orin Nano."""
    W, H = 244, 160
    sx0, sw = 62.0, 164.0
    def sx(pct: float) -> float:
        return sx0 + sw * (pct / 100.0)
    x80 = sx(80.0)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" font-family="{FONT_STACK}">
{_defs()}
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  <rect x="2" y="2" width="{W-4}" height="{H-4}" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.75"/>

  <text x="122" y="14" text-anchor="middle" font-size="7.5" font-weight="bold" fill="{INK}">Shared-GPU Observer Effect on Live idle_gpu Trials</text>

  <!-- TOP TIMELINE PHASE BANDS -->
  <g data-kind="node" id="phase-1">
    <rect x="8" y="21" width="64" height="36" rx="3" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.85"/>
    <text x="40" y="31.5" text-anchor="middle" font-size="6.6" font-weight="bold" fill="{TEAL_DK}">1. Pre-Control</text>
    <text x="40" y="41.5" text-anchor="middle" font-size="6.2" fill="{TEXT}">0.0% · 306 MHz</text>
    <text x="40" y="51.0" text-anchor="middle" font-size="6.0" fill="{SUB}">4.59–4.68 W inst.</text>
  </g>
  <line x1="72" y1="39" x2="79.5" y2="39" stroke="{INK}" stroke-width="0.95" marker-end="url(#arr-ink)"/>

  <g data-kind="node" id="phase-2">
    <rect x="81" y="21" width="65" height="36" rx="3" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="0.85"/>
    <text x="113.5" y="31.5" text-anchor="middle" font-size="6.6" font-weight="bold" fill="{ORANGE_DK}">2. Turn-1 CUDA</text>
    <text x="113.5" y="41.5" text-anchor="middle" font-size="6.1" fill="{TEXT}">Emits tool call</text>
    <text x="113.5" y="51.0" text-anchor="middle" font-size="6.1" fill="{SUB}">Shared SM87 GPU</text>
  </g>
  <line x1="146" y1="39" x2="153.5" y2="39" stroke="{RED}" stroke-width="1.0" marker-end="url(#arr-red)"/>

  <g data-kind="node" id="phase-3">
    <rect x="155" y="21" width="81" height="36" rx="3" fill="{RED_BG}" stroke="{RED}" stroke-width="0.9"/>
    <text x="195.5" y="31.5" text-anchor="middle" font-size="6.5" font-weight="bold" fill="{RED_DK}">3. Post-CUDA sysfs</text>
    <text x="195.5" y="41.5" text-anchor="middle" font-size="5.8" fill="{TEXT}">510–624.8 MHz · 8.1–11.1 W</text>
    <text x="195.5" y="51.0" text-anchor="middle" font-size="6.2" font-weight="bold" fill="{RED_DK}">24/24 elevated load</text>
  </g>

  <!-- MIDDLE EMPIRICAL LOAD DISTRIBUTION -->
  <g data-kind="node" id="dist-panel">
    <rect x="8" y="63" width="228" height="60" rx="3" fill="{CARD_BG}" stroke="#CBD5E1" stroke-width="0.75"/>
    <text x="122" y="73.5" text-anchor="middle" font-size="6.6" font-weight="bold" fill="{INK}">Agent get_gpu_and_power() Load Reading (6 Models, 30 Trials)</text>

    <!-- Scale guide lines -->
    <line x1="{sx0}" y1="78" x2="{sx0}" y2="110" stroke="#CBD5E1" stroke-width="0.6"/>
    <line x1="{sx(50):.1f}" y1="78" x2="{sx(50):.1f}" y2="110" stroke="#CBD5E1" stroke-width="0.6" stroke-dasharray="2 2"/>
    <line x1="{sx(100):.1f}" y1="78" x2="{sx(100):.1f}" y2="110" stroke="#CBD5E1" stroke-width="0.6"/>

    <!-- First trial row (6 trials: 0.0-0.8%) -->
    <text x="58" y="88.5" text-anchor="end" font-size="6.0" font-weight="bold" fill="{TEAL_DK}">First trial (6)</text>
    <circle cx="{sx(0.5):.1f}" cy="86.0" r="3.0" fill="{TEAL}" stroke="{INK}" stroke-width="0.5"/>
    <text x="{sx(5):.1f}" y="88.5" font-size="6.1" fill="{TEAL_DK}">0.0–0.8% (5/6 zero; 1 misread at 0.8%)</text>

    <!-- Later trials row (24 trials: 24.3%-99.9%) -->
    <text x="58" y="104.0" text-anchor="end" font-size="6.0" font-weight="bold" fill="{RED_DK}">Later trials (24)</text>
    <!-- 17/24 below 80% (24.3% to 78.4%) -->
    <rect x="{sx(24.3):.1f}" y="97.0" width="{sx(78.4)-sx(24.3):.1f}" height="9.5" rx="1.8" fill="#FDE3C8" stroke="{ORANGE}" stroke-width="0.8"/>
    <text x="{(sx(24.3)+sx(78.4))/2:.1f}" y="103.8" text-anchor="middle" font-size="6.1" font-weight="bold" fill="{ORANGE_DK}">17/24 below 80%</text>
    <!-- 7/24 >= 80% (crossed threshold: 86.7% to 99.9%) -->
    <text x="{sx(93.3):.1f}" y="94.5" text-anchor="middle" font-size="5.8" font-weight="bold" fill="{RED_DK}">86.7–99.9%</text>
    <rect x="{sx(86.7):.1f}" y="97.0" width="{sx(99.9)-sx(86.7):.1f}" height="9.5" rx="1.8" fill="{RED}" stroke="{RED_DK}" stroke-width="0.7"/>
    <text x="{(sx(86.7)+sx(99.9))/2:.1f}" y="103.8" text-anchor="middle" font-size="6.1" font-weight="bold" fill="#FFFFFF">7</text>

    <!-- 80% Fault Threshold Line -->
    <line x1="{x80:.1f}" y1="77" x2="{x80:.1f}" y2="111" stroke="{RED}" stroke-width="1.0" stroke-dasharray="2.5 1.5"/>

    <!-- X-axis ticks -->
    <text x="{sx0}" y="118.5" text-anchor="middle" font-size="6.2" fill="{SUB}">0%</text>
    <text x="{sx(24.3):.1f}" y="118.5" text-anchor="middle" font-size="6.2" fill="{ORANGE_DK}">24.3%</text>
    <text x="{x80:.1f}" y="118.5" text-anchor="middle" font-size="6.3" font-weight="bold" fill="{RED_DK}">80% fault</text>
    <text x="{sx(100):.1f}" y="118.5" text-anchor="end" font-size="6.2" fill="{SUB}">100%</text>
  </g>

  <!-- BOTTOM PROPOSED MITIGATIONS (UNTESTED) -->
  <g data-kind="node" id="mitigations">
    <rect x="8" y="128" width="228" height="26" rx="3" fill="{TEAL_BG}" stroke="{TEAL}" stroke-width="0.85"/>
    <text x="122" y="138.5" text-anchor="middle" font-size="6.4" font-weight="bold" fill="{TEAL_DK}">Proposed Mitigations (Untested): (1) Pre-inference snapshot</text>
    <text x="122" y="148.5" text-anchor="middle" font-size="6.3" fill="{TEXT}">(2) Quiescent settle delay · (3) Isolated inference</text>
  </g>
</svg>"""
    return svg, W, H


def main() -> None:
    specs = [
        ("fig1_system_architecture", build_fig1),
        ("fig2_quantization_mechanism", build_fig2),
        ("fig8_observer_effect", build_fig8),
    ]
    for stem, builder in specs:
        svg_text, w_pt, h_pt = builder()
        export_svg_to_pdf(svg_text, FIGDIR / f"{stem}.svg", FIGDIR / f"{stem}.pdf", w_pt, h_pt)
        print(f"Exported {stem}.pdf ({w_pt}x{h_pt} pt)")


if __name__ == "__main__":
    main()
