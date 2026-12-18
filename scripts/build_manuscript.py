# Builds the Journal of Voice manuscript (.docx) and the supplementary file from the results bundle.
# All numbers in the Results text are read from the result CSV files; a few paired-difference values come from the
# bootstrap output printed in the analysis notebook and are listed in HARD below.
import re, sys, json
from pathlib import Path
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/bundle/results")
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/claude/work/out")
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/home/claude/work/out")
GITHUB = "[GitHub URL to be inserted]"
HARD = dict(d_ssl_praat_wb=("-0.003", "-0.048", "+0.042"), d_ssl_praat_bl=("-0.010", "-0.055", "+0.035"), max_upper="+0.069")

# ------------------------------------------------------------------ data
ls = {v: pd.read_csv(RES / f"loco_summary_{v}.csv") for v in ("wb16k", "bl8k")}
pw = pd.read_csv(RES / "probe_within_wb16k.csv")
bw = pd.read_csv(RES / "baseline_within_wb16k.csv")
nv = pd.read_csv(RES / "naive_vs_controlled.csv")
ci = pd.read_csv(RES / "corpus_identity_v2.csv")
sv = pd.read_csv(RES / "severity_sensitivity_pvqd.csv")
tp = pd.read_csv(RES / "table_participants.csv")

def L(var, row, tgt="macro"):
    r = ls[var][(ls[var].row == row) & (ls[var].target == tgt)].iloc[0]; return r.auc_mean, r.lo, r.hi
def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def ciS(t, d=2): return f"{t[0]:.{d}f} ({t[1]:.{d}f}\u2013{t[2]:.{d}f})"
def mac(var, row): return L(var, row)
nvd = nv.set_index(["set", "feature"])["auc"]
mpr = bw[(bw.set == "SVD_matched") & (bw.clf == "logreg")].set_index("features")["auc_mean"]
age_matched = pw[(pw.set == "SVD_matched") & (pw.model == "age_sex")].auc_mean.iloc[0]
def pwv(s, m, l): return pw[(pw.set == s) & (pw.model == m) & (pw.layer == l)].auc_mean.iloc[0]
def sevp(s):
    m = re.match(r"([\d.]+) \[([\d.]+),([\d.]+)\] n=(\d+)/(\d+)", s); return float(m[1]), float(m[2]), float(m[3]), int(m[4]), int(m[5])
def sevr(s):
    m = re.match(r"([\d.]+) \[([\d.]+),([\d.]+)\]", s); return float(m[1])
def sev(var, site, feat, col): return sevp(sv[(sv.variant == var) & (sv.site == site) & (sv.feature == feat)].iloc[0][col])
sset = ["praat", "praat+mfcc", "SSL selected (wav2vec2_L1)"]
def srange(col, var="wb16k"):
    v = [sev(var, s, f, col)[0] for s in ("PVQD44k", "PVQDPT") for f in sset]; return min(v), max(v)
rho_vals = [sevr(sv[(sv.variant == "wb16k") & (sv.site == s) & (sv.feature == f)].iloc[0].rho_with_CAPEV) for s in ("PVQD44k", "PVQDPT") for f in sset]
# layer profile
prof = {m: pw[pw.model == m].groupby("layer").auc_mean.mean() for m in ("wav2vec2", "hubert", "wavlm")}
peak = {m: (int(p.idxmax()), float(p.max())) for m, p in prof.items()}
# within-corpus best/median
def wbest(s):
    d = pw[(pw.set == s) & (pw.model != "age_sex")]; r = d.loc[d.auc_mean.idxmax()]; return r.model, int(r.layer), r.auc_mean, d.auc_mean.median()
wb = {s: wbest(s) for s in pw.set.unique()}
# corpus identity
def cid(var):
    d = ci[ci.variant == var].set_index("feature"); ssl = d[d.index.str.contains("_L")]; b = ssl.bal_acc.idxmax()
    return d, b
cid_wb, best_wb = cid("wb16k"); cid_bl, best_bl = cid("bl8k")
tab = lambda d, k: d.loc[k, "bal_acc"]
w = ls["wb16k"][ls["wb16k"].row == "SSL any (selected)"].set_index("target").feature
b8 = ls["bl8k"][ls["bl8k"].row == "SSL any (selected)"].set_index("target").feature
def lay(x): m, l = x.split("_L"); return {"wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM"}[m] + f" layer {l}"

# ------------------------------------------------------------------ references (AMA 11, abbreviations per Index Medicus)
R = {
"Mendoza": "Forero Mendoza L, Cataldo E, de Mello Junior H, Kohler M, Batista E, Pacheco MA. Clinical Praat parameters and cepstral representations for speaker-independent voice pathology detection: the influence of age and dysphonia severity. <i>J Voice</i>. Published online 2026. doi:10.1016/j.jvoice.2026.10.051",
"Maniaci": "Maniaci A, La Quatra M, Di Modica MS, et al. Voice as a candidate digital biomarker: preliminary comparison of classical acoustic analysis and self-supervised learning models. <i>J Voice</i>. Published online 2026. doi:10.1016/j.jvoice.2026.10.033",
"Cai": "Cai J, Song Y, Wu J, Chen X. Voice disorder classification using wav2vec 2.0 feature extraction. <i>J Voice</i>. Published online 2024. doi:10.1016/j.jvoice.2024.09.002",
"Aljarallah": "Aljarallah NA, Dutta AK, Sait ARW. Image classification-driven speech disorder detection using deep learning technique. <i>SLAS Technol</i>. 2025;32:100261. doi:10.1016/j.slast.2025.100261",
"Latiff": "Abdul Latiff NM, Al-Dhief FT, Md Sazihan NFS, et al. Voice pathology detection using machine learning algorithms based on different voice databases. <i>Results Eng</i>. 2025;25:103937. doi:10.1016/j.rineng.2025.103937",
"Mittapalle": "Mittapalle KR. Automatic classification of functional dysphonia using voc2vec speech representations. <i>J Voice</i>. Published online 2026. doi:10.1016/j.jvoice.2026.03.041",
"Murthi": "Murthi KN, Rajesh R, Manasa V, Aksaya KKS, Lal GJ. Age-controlled, speaker-independent voice pathology screening with multifractal and acoustic features on the German Saarbr\u00fccken Voice Database. <i>Commun Comput Inf Sci</i>. 2026:313-326. doi:10.1007/978-3-032-47180-2_21",
"Geirhos": "Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. <i>Nat Mach Intell</i>. 2020;2(11):665-673. doi:10.1038/s42256-020-00257-z",
"Kapoor": "Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. <i>Patterns (N Y)</i>. 2023;4(9):100804. doi:10.1016/j.patter.2023.100804",
"Zakariah": "Zakariah M, Al-Razgan M, Alfakih T. Pathological voice classification using MEEL features and SVM-TabNet model. <i>Speech Commun</i>. 2024;162:103100. doi:10.1016/j.specom.2024.103100",
"Salhi": "Salhi L, Gammoudi M, ben Salah R. Automatic multiclass classification of voice disorders using cochlear-inspired cepstral features and deep learning networks. <i>J Voice</i>. Published online 2026. doi:10.1016/j.jvoice.2026.10.057",
"Mahmood": "Mahmood SA. Multi-dimensional features extraction for voice pathology detection based on deep learning methods. <i>J Voice</i>. Published online 2025. doi:10.1016/j.jvoice.2024.12.048",
"Baevski": "Baevski A, Zhou H, Mohamed A, Auli M. wav2vec 2.0: a framework for self-supervised learning of speech representations. <i>Adv Neural Inf Process Syst</i>. 2020;33:12449-12460.",
"HuBERT": "Hsu WN, Bolte B, Tsai YHH, Lakhotia K, Salakhutdinov R, Mohamed A. HuBERT: self-supervised speech representation learning by masked prediction of hidden units. <i>IEEE/ACM Trans Audio Speech Lang Process</i>. 2021;29:3451-3460. doi:10.1109/TASLP.2021.3122291",
"WavLM": "Chen S, Wang C, Chen Z, et al. WavLM: large-scale self-supervised pre-training for full stack speech processing. <i>IEEE J Sel Top Signal Process</i>. 2022;16(6):1505-1518. doi:10.1109/JSTSP.2022.3188113",
"Pasad": "Pasad A, Shi B, Livescu K. Comparative layer-wise analysis of self-supervised speech models. In: <i>ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing</i>. IEEE; 2023:1-5. doi:10.1109/ICASSP49357.2023.10096149",
"Walden": "Walden PR. Perceptual Voice Qualities Database (PVQD): database characteristics. <i>J Voice</i>. 2022;36(6):875.e15-875.e23. doi:10.1016/j.jvoice.2020.10.001",
"Cesari": "Cesari U, De Pietro G, Marciano E, Niri C, Sannino G, Verde L. A new database of healthy and pathological voices. <i>Comput Electr Eng</i>. 2018;68:310-321. doi:10.1016/j.compeleceng.2018.04.008",
"Goldberger": "Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. <i>Circulation</i>. 2000;101(23):e215-e220. doi:10.1161/01.CIR.101.23.e215",
"SVD": "P\u00fctzer M, Barry WJ. Saarbruecken Voice Database. Institute of Phonetics, Saarland University. Accessed December 2026. https://stimmdb.coli.uni-saarland.de/",
"Kempster": "Kempster GB, Gerratt BR, Verdolini Abbott K, Barkmeier-Kraemer J, Hillman RE. Consensus auditory-perceptual evaluation of voice: development of a standardized clinical protocol. <i>Am J Speech Lang Pathol</i>. 2009;18(2):124-132. doi:10.1044/1058-0360(2008/08-0017)",
"Jadoul": "Jadoul Y, Thompson B, de Boer B. Introducing Parselmouth: a Python interface to Praat. <i>J Phon</i>. 2018;71:1-15. doi:10.1016/j.wocn.2018.07.001",
"Hillenbrand": "Hillenbrand J, Houde RA. Acoustic correlates of breathy vocal quality: dysphonic voices and continuous speech. <i>J Speech Hear Res</i>. 1996;39(2):311-321. doi:10.1044/jshr.3902.311",
"Wolf": "Wolf T, Debut L, Sanh V, et al. Transformers: state-of-the-art natural language processing. In: <i>Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations</i>. Association for Computational Linguistics; 2020:38-45. doi:10.18653/v1/2020.emnlp-demos.6",
"Radford": "Radford A, Kim JW, Xu T, Brockman G, McLeavey C, Sutskever I. Robust speech recognition via large-scale weak supervision. In: <i>Proceedings of the 40th International Conference on Machine Learning</i>. PMLR; 2023;202:28492-28518.",
"Pedregosa": "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python. <i>J Mach Learn Res</i>. 2011;12:2825-2830.",
"Austin": "Austin PC. Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. <i>Stat Med</i>. 2009;28(25):3083-3107. doi:10.1002/sim.3697",
"TRIPOD": "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. <i>BMJ</i>. 2024;385:e078378. doi:10.1136/bmj-2023-078378",
"Chowkalli": "Chowkalli Veerabhadrappa R, Phadke KV, Dhrruvakumar S. Exploring relationships between cepstral measures, perceptual voice ratings, and clinical voice diagnoses using sustained vowel /a/. <i>J Voice</i>. Published online 2026. doi:10.1016/j.jvoice.2026.10.054",
"Akbulut": "Akbulut E, \u00c7iyiltepe MM, \u00c7elik \u00d6. Comparison of AI-based GRBASZero and clinicians' perceptual voice assessment with multiparametric voice measures in dysphonic Turkish-speaking individuals. <i>J Voice</i>. Published online 2026. doi:10.1016/j.jvoice.2026.10.020",
}

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for a in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, a, Inches(1))
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(0)
ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); sec._sectPr.append(ln)
# page number footer
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run(); fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE"); r._r.append(fld)

CITE_ORDER = []
def cite_nums(keys):
    for k in keys:
        if k not in CITE_ORDER: CITE_ORDER.append(k)
def fmt_cite(keys):
    nums = sorted(CITE_ORDER.index(k) + 1 for k in keys); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(str(nums[i]) if j == i else (f"{nums[i]},{nums[j]}" if j == i + 1 else f"{nums[i]}\u2013{nums[j]}")); i = j + 1
    return ",".join(out)
TOK = re.compile(r"(\[\[r:[A-Za-z0-9,]+\]\]|<i>.*?</i>|<b>.*?</b>|<sub>.*?</sub>|<sup>.*?</sup>)")
def add_runs(p, text, size=None, bold=False, italic=False, color=None):
    for part in TOK.split(text):
        if not part: continue
        if part.startswith("[[r:"):
            run = p.add_run(fmt_cite(part[4:-2].split(","))); run.font.superscript = True
        elif part.startswith("<i>"): run = p.add_run(part[3:-4]); run.italic = True
        elif part.startswith("<b>"): run = p.add_run(part[3:-4]); run.bold = True
        elif part.startswith("<sub>"): run = p.add_run(part[5:-6]); run.font.subscript = True
        elif part.startswith("<sup>"): run = p.add_run(part[5:-6]); run.font.superscript = True
        else: run = p.add_run(part)
        if size: run.font.size = Pt(size)
        if bold: run.bold = True
        if italic and not part.startswith("<i>"): run.italic = True
        if color: run.font.color.rgb = RGBColor(*color)
    return p
def para(text, align=None, double=True, size=None, bold=False, italic=False, indent=True, after=0, keep=False):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE if double else WD_LINE_SPACING.SINGLE
    if indent: pf.first_line_indent = Inches(0.4)
    pf.space_after = Pt(after)
    if align: p.alignment = align
    if keep: pf.keep_with_next = True
    add_runs(p, text, size=size, bold=bold, italic=italic); return p
def h1(t):
    p = para(t.upper(), double=False, bold=True, indent=False, after=6, keep=True); p.paragraph_format.space_before = Pt(12); return p
def h2(t):
    p = para(t, double=False, bold=True, indent=False, after=6, keep=True); p.paragraph_format.space_before = Pt(8); return p
def border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn("w:tcBorders"))
    if b is None: b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, val in kw.items():
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), val); e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); b.append(e)
def table(caption, header, rows, widths=None, note=None, fs=9, first_col_left=True):
    para(caption, double=False, indent=False, after=4, keep=True, size=11)
    t = doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; c.text = ""; add_runs(c.paragraphs[0], h, size=fs, bold=True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
        border(c, top="single", bottom="single")
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i + 1].cells[j]; c.text = ""; add_runs(c.paragraphs[0], str(v), size=fs)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
            if i == len(rows) - 1: border(c, bottom="single")
    if widths:
        for row in t.rows:
            for j, wd in enumerate(widths): row.cells[j].width = Inches(wd)
    if note: para(note, double=False, indent=False, size=9, after=10).paragraph_format.space_before = Pt(3)
    else: doc.add_paragraph()
    return t
def figure(path, caption, width=6.5):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    para(caption, double=False, indent=False, size=10, after=12)

# ------------------------------------------------------------------ text (content blocks)
B = []   # (kind, payload)
def P(t): B.append(("p", t))
def H1(t): B.append(("h1", t))
def H2(t): B.append(("h2", t))
def FIGB(path, cap): B.append(("fig", (path, cap)))
def TABB(cap, hdr, rows, widths=None, note=None): B.append(("tab", (cap, hdr, rows, widths, note)))

# numbers used in the text
S, V, Q4, QP = "SVD", "VOICED", "PVQD44k", "PVQDPT"
age_nv = nvd[("SVD", "age_sex")]; praat_nv = nvd[("SVD", "praat")]; w2v_nv = nvd[("SVD", "wav2vec2_L1")]
pool_age = nvd[("POOLED_random_split", "age_sex")]; pool_w2v = nvd[("POOLED_random_split", "wav2vec2_L1")]; pool_praat = nvd[("POOLED_random_split", "praat")]
mwb = {k: mac("wb16k", k) for k in ["age_sex", "praat", "mfcc", "praat+mfcc", "wav2vec2 (layer selected)", "hubert (layer selected)", "wavlm (layer selected)", "SSL any (selected)", "wav2vec2 L6 (fixed)"]}
mbl = {k: mac("bl8k", k) for k in mwb}
tpi = tp.set_index("set")

# ---- Abstract text pieces (checked for length below)
ABS = [
("Objectives/Hypothesis.", "To test whether frozen self-supervised speech models (wav2vec 2.0, HuBERT, WavLM) detect dysphonia from sustained vowels better than Praat and cepstral features when the test corpus is unseen and age and sex are controlled. The hypothesis was that embeddings would outperform classical features under this stricter design."),
("Study Design.", "Retrospective, multi-database, speaker-independent prediction-model evaluation on public data, reported with TRIPOD+AI as a guide."),
("Methods.", "Sustained /a/ recordings from the Saarbr\u00fccken (German), VOICED (Italian) and Perceptual Voice Qualities (English, two recording sites) databases were reduced to 0.5-second windows at 16 kHz, with an additional 8 kHz-limited copy. Age- and sex-matched cohorts were built for the three corpora with unbalanced age. Layer-wise embeddings from three frozen encoders were compared with Praat and MFCC features in leave-one-corpus-out tests, with the layer chosen without the held-out corpus. Speaker-level bootstrap intervals were used throughout."),
("Results.", f"On all adult Saarbr\u00fccken recordings, age and sex alone gave an AUC of {f2(age_nv)}, which fell to {f2(age_matched)} after matching. In leave-one-corpus-out testing (wideband), the macro AUC was {f2(mwb['praat'][0])} for Praat ({f2(mwb['praat'][1])}\u2013{f2(mwb['praat'][2])}), {f2(mwb['praat+mfcc'][0])} for Praat plus MFCC and {f2(mwb['SSL any (selected)'][0])} for the best embedding ({f2(mwb['SSL any (selected)'][1])}\u2013{f2(mwb['SSL any (selected)'][2])}); the paired difference between embedding and Praat was {HARD['d_ssl_praat_wb'][0]} ({HARD['d_ssl_praat_wb'][1]} to {HARD['d_ssl_praat_wb'][2]}). A fixed middle layer of wav2vec 2.0 performed worse ({f2(mwb['wav2vec2 L6 (fixed)'][0])}). The recording corpus of healthy speakers could be decoded with a balanced accuracy of up to {f2(tab(cid_wb, best_wb))} (chance 0.25), mainly from early layers. On the English corpus, AUC was {f2(srange('normal_vs_mild')[0])}\u2013{f2(srange('normal_vs_mild')[1])} for normal versus mild and {f2(srange('normal_vs_mod_sev_STRICT')[0])}\u2013{f2(srange('normal_vs_mod_sev_STRICT')[1])} for normal versus moderate or severe voices."),
("Conclusions.", "Under matched, cross-corpus testing, frozen embeddings were not better than twelve Praat measures, and both detected moderate to severe dysphonia far better than mild dysphonia. Demographic-only baselines, held-out corpora, target-blind layer selection and severity-stratified reporting are recommended for future studies."),
]
KEYWORDS = "Voice pathology\u2013Dysphonia\u2013Self-supervised learning\u2013Cross-corpus generalization\u2013Sustained vowel\u2013Dataset shift"

# ---- Introduction
H1("Introduction")
P("Dysphonia affects an estimated 6% to 9% of the general population and is more frequent among occupational voice users, and delayed identification of vocal fold lesions or neurogenic voice disorders can compromise treatment.[[r:Mendoza]] Laryngeal examination and auditory-perceptual rating remain the clinical reference, yet both depend on expertise and on access to specialist services.[[r:Latiff]] Acoustic analysis of a sustained vowel offers an inexpensive and repeatable adjunct, and automatic detection from short recordings has therefore attracted steady attention.[[r:Zakariah,Salhi,Mahmood]]")
P("Self-supervised speech models such as wav2vec 2.0, HuBERT and WavLM learn general-purpose representations from large amounts of unlabeled audio and have reshaped speech technology.[[r:Baevski,HuBERT,WavLM]] Their use in voice pathology is recent. In a study of the VOICED database, wav2vec 2.0 features combined with classical classifiers reached an accuracy of 0.98 under stratified cross-validation.[[r:Cai]] A multicentre Italian cohort compared Praat measures, frozen embeddings and fine-tuned encoders on a speaker-disjoint test set of 40 adults and reported the highest accuracy, 95%, for an end-to-end fine-tuned model, against 90% for the best frozen model and 85% for Praat with a support vector machine; the authors themselves pointed to the small test set and to an age and sex imbalance between groups.[[r:Maniaci]] Foundation-model representations have also been applied to functional dysphonia.[[r:Mittapalle]]")
P("Reported performance, however, depends strongly on how a model is evaluated. Accuracies of 0.98 and above have been obtained within a single database, in one case with data augmentation applied before the cross-validation split and in another with a random partition of pooled VOICED and LANNA recordings.[[r:Cai,Aljarallah]] When evaluation is made speaker-independent on the complete Saarbr\u00fccken Voice Database, results are more modest: with speaker-grouped nested cross-validation, a support vector machine on engineered features reached a recording-level AUC of 0.775, an adapted wav2vec 2.0 model reached 0.726, and about 60% of pathological sessions had acoustic voice quality within the healthy range.[[r:Mendoza]] Testing across databases is rarer still. One study that included a cross-database scenario with classical algorithms reported accuracies of up to 85.7%.[[r:Latiff]]")
P("Three properties of public voice corpora make such comparisons fragile. First, the groups differ in age and sex; in the Saarbr\u00fccken database, healthy speakers are on average 27.9 years old and pathological speakers 50.7 years old.[[r:Mendoza]] A classifier can therefore learn age in place of pathology, a form of shortcut learning.[[r:Geirhos]] Second, corpora differ in language, microphone, sampling rate and recording site, so that every recording carries a signature that can be recognized without any reference to the voice. Third, procedures that mix recordings from one database across training and test partitions allow information to leak between them and inflate performance.[[r:Kapoor]] An age-controlled and speaker-independent design has begun to appear for multifractal and acoustic features on the Saarbr\u00fccken database,[[r:Murthi]] but how frozen foundation-model embeddings behave under such control and across several corpora has, to the knowledge of the authors, not been examined systematically.")
P("This study asks whether frozen self-supervised embeddings detect dysphonia in sustained vowels better than classical Praat and cepstral features when three conditions are met: the test corpus is never seen in training, groups are matched on age and sex, and the embedding layer is chosen without access to the test corpus. Three further questions follow. How much of the apparent accuracy of simple evaluations comes from age and sex alone? Do the embeddings encode the identity of the recording corpus? Does accuracy depend on the severity of dysphonia? The working hypothesis was that embeddings would outperform Praat and MFCC features under this stricter design. Three public databases in German, Italian and English were used, and the whole analysis relies on open data and open models so that it can be repeated.")

# ---- Methods
H1("Methods")
H2("Study design and reporting")
P("This was a retrospective, multi-database evaluation of diagnostic prediction models built on public recordings of sustained /a/. The study was not preregistered. Reporting follows the TRIPOD+AI guidance for prediction-model studies,[[r:TRIPOD]] and the mapping of its items to sections of this article is given in the Supplementary Material. The complete workflow is shown in Figure 1: corpora were standardized into one recording unit, matched on age and sex, converted into frozen feature sets and evaluated by holding out one corpus at a time.")
FIGB(FIG / "Figure1_framework.png", "<b>Figure 1.</b> Study framework. (1) Three public corpora with sustained /a/ recordings. (2) Each recording is reduced to a 0.5-second steady window in a wideband (16 kHz) and an 8 kHz-limited version. (3) Age- and sex-matched cohorts are formed where age differs between groups. (4) Frozen feature sets: 13 layers of three self-supervised encoders, and Praat and MFCC features. (5) Leave-one-corpus-out evaluation, with the embedding layer chosen without the held-out corpus. (6) Macro AUC over three corpora with 95% bootstrap confidence intervals (bars, wideband shown for the 8 kHz-limited variant). SMD, standardized mean difference; SSL, self-supervised learning.")
H2("Corpora")
P("The Saarbr\u00fccken Voice Database (SVD) contains sustained vowels from German speakers with and without voice disorders, recorded at 50 kHz.[[r:SVD]] One randomly chosen session per speaker was used (seed 42), so that each speaker contributes one recording. The VOICED database comprises sustained /a/ recordings from Italian speakers, sampled at 8 kHz and distributed through PhysioNet.[[r:Cesari,Goldberger]] The Perceptual Voice Qualities Database (PVQD) contains English recordings with auditory-perceptual ratings on the CAPE-V and GRBAS scales and is released under a CC BY 4.0 license.[[r:Walden,Kempster]] PVQD was recorded at two sites with different sampling rates, and the two subsets, PVQD-44k (44.1 kHz) and PVQD-PT (25 kHz), were treated as separate domains.")
P("Labels differ by corpus. SVD and VOICED labels are clinical diagnoses (healthy or pathological). PVQD labels are perceptual: the overall severity rating was grouped as normal, mild, moderate or severe. A diagnosis-based label was not used for PVQD because the diagnosis field was perfectly confounded with sampling rate and recording site. The primary PVQD label contrasts normal with mild, moderate and severe voices together (broad label). A strict label, normal versus moderate and severe with mild voices excluded, was used as a sensitivity analysis. Only adults aged 18 to 70 years were included.")
H2("Recording standardization")
P("One 0.5-second window of steady phonation was selected from each recording and normalized to a root-mean-square level of 0.05. Windows met the steadiness criteria at the first level (level 0) or, when no such window existed, a relaxed criterion (fallback levels 1 and 2). Four short pathological SVD recordings yielded no window and were excluded. Every window was prepared in two variants: a wideband version at 16 kHz and a bandlimited version obtained by resampling from 16 kHz to 8 kHz and back, which equalizes the usable bandwidth to that of VOICED and tests whether bandwidth acts as a shortcut.")
P("PVQD files contain sentences and vowels in one recording. The sustained /a/ was located by matching Whisper-small transcripts[[r:Radford]] to the six CAPE-V sentences and by splitting merged vowel blocks on the first formant. This procedure was validated by blind listening to 12 recordings, with 12 of 12 judged correct (lower 95% confidence bound about 74%). Of 294 PVQD files, 64 had no usable /a/ window, and exclusion was more frequent in severe voices (38%) than in normal voices (15%), a bias discussed under limitations.")
H2("Age and sex matching")
P("Within each corpus, dysphonic and normal speakers were matched by coarsened exact matching on 10-year age bands and sex, with at least three speakers per class in every retained cell. Balance was quantified by the standardized mean difference (SMD) of age.[[r:Austin]] Matching was applied to SVD, VOICED and PVQD-44k. In PVQD-PT, age was already balanced (SMD 0.12), and matching would have kept only nine speakers per class, so all 61 adults were used. Matched sets for the strict PVQD label were too small to use (six and three speakers per class); the strict label was therefore evaluated within the sets matched for the broad label.")
H2("Features")
P("Twelve Praat measures were extracted with Parselmouth:[[r:Jadoul]] mean and standard deviation of fundamental frequency, voiced fraction, three jitter measures (local, rap, ppq5), four shimmer measures (local, apq3, apq5, apq11), harmonics-to-noise ratio and smoothed cepstral peak prominence.[[r:Hillenbrand]] Jitter and shimmer were log-transformed. MFCC features consisted of the mean and standard deviation of 13 coefficients (26 values; 512-point FFT, 10 ms hop, 40 mel bands). Self-supervised embeddings were taken from three base-size encoders, wav2vec2-base, hubert-base-ls960 and wavlm-base, loaded through the Transformers library.[[r:Wolf]] All three were pretrained on English read speech and were kept frozen. For each window, the hidden states of all 13 layers (the embedding output and 12 transformer layers, numbered 0 to 12) were averaged over time, which gave one 768-dimensional vector per layer.")
H2("Classifiers and evaluation")
P("Every feature set was classified with standardized, L2-regularized logistic regression with balanced class weights and an inner three-fold search for the regularization strength (scikit-learn).[[r:Pedregosa]] A radial-basis support vector machine was added for the classical baselines within corpora. The random seed was 42. Area under the receiver operating characteristic curve (AUC) was the primary metric.")
P("Four evaluation designs were used. Within-corpus performance was estimated by speaker-disjoint five-fold cross-validation repeated twice. Pairwise transfer trained a model on one domain and tested it on each other domain. In leave-one-corpus-out (LOCO) testing, a model was trained on the remaining corpora and tested on the held-out one; PVQD was held out as one corpus, and its two sites were scored separately and never pooled. To avoid optimistic selection, the layer for each held-out corpus was chosen using only transfer AUCs among the training corpora, never the target corpus. The composite \u201cbest SSL\u201d row allowed the choice among all three encoders and all 13 layers, and a fixed wav2vec 2.0 layer 6 served as a reference without selection. The macro AUC averaged three values: SVD, VOICED and the mean of the two PVQD sites. Confidence intervals (95%) were percentile intervals from 2,000 stratified bootstrap resamples at the speaker level, and differences between feature sets were computed on the same resamples.")
H2("Additional analyses")
P("Four additional analyses addressed the secondary questions. The naive-versus-controlled comparison repeated within-corpus evaluation on all adults and on matched sets, and compared pooled random-split evaluation (all four domains mixed, 1,921 recordings) with LOCO. The corpus-identity probe predicted which of four domains a healthy recording came from (healthy speakers only; chance balanced accuracy 0.25; five-fold cross-validation) from layers 0, 2, 4, 6, 8, 10 and 12 and from the classical features. The severity analysis trained on SVD and VOICED and tested on each PVQD site for the broad, mild-only and strict labels, with Spearman correlation between predicted risk and CAPE-V severity. A sensitivity analysis removed windows selected under fallback levels.")
H2("Software, data and ethics")
P("Analyses were run in Python 3.13 with torch 2.14, transformers 5.24, scikit-learn 1.6, librosa 0.11 and praat-parselmouth 0.4.7; embeddings were extracted on a single NVIDIA T4 graphics processor. All data are public and de-identified, and no new data were collected. Ethical approval and consent were obtained by the database creators as described in the original reports,[[r:Walden,Cesari]] and this secondary analysis required no further review.")

# ---- Results
H1("Results")
H2("Cohorts and standardization")
s_all, s_m = tpi.loc["SVD (all adults)"], tpi.loc["SVD (matched)"]; v_all, v_m = tpi.loc["VOICED (all adults)"], tpi.loc["VOICED (matched)"]
p_all, p_m = tpi.loc["PVQD_44k (all adults)"], tpi.loc["PVQD_44k (matched)"]; t_all = tpi.loc["PVQD_PT (all adults)"]
n_total = int(s_all.n_dysphonic + s_all.n_normal + v_all.n_dysphonic + v_all.n_normal + p_all.n_dysphonic + p_all.n_normal + t_all.n_dysphonic + t_all.n_normal)
P(f"The adult analysis sets contained {n_total:,} recordings: {int(s_all.n_dysphonic + s_all.n_normal):,} from SVD, {int(v_all.n_dysphonic + v_all.n_normal)} from VOICED, {int(p_all.n_dysphonic + p_all.n_normal)} from PVQD-44k and {int(t_all.n_dysphonic + t_all.n_normal)} from PVQD-PT (Table 1). Before matching, dysphonic speakers were older than normal speakers in every corpus except PVQD-PT, most strongly in SVD (age SMD {s_all.age_smd:.2f}). Matching reduced the SMD to {s_m.age_smd:.2f} in SVD ({int(s_m.n_dysphonic)} speakers per class), {v_m.age_smd:.2f} in VOICED ({int(v_m.n_dysphonic)} per class) and {p_m.age_smd:.2f} in PVQD-44k ({int(p_m.n_dysphonic)} per class). In PVQD-PT, the SMD was {t_all.age_smd:.2f} without matching. PVQD-44k contained 68 normal, 40 mild, 12 moderate and 3 severe adult recordings, and PVQD-PT contained 22 normal, 19 mild, 10 moderate and 10 severe recordings.")
def row(name, a, b, lang):
    return [name, lang, f"{int(a)}/{int(b)}", f"{ARR[0]:.1f} ({ARR[1]:.1f})", f"{ARR[2]:.1f} ({ARR[3]:.1f})", f"{ARR[4]:.0f}/{ARR[5]:.0f}", f"{ARR[6]:.2f}"]
trows = []
for key, nm, lang in [("SVD (all adults)", "SVD, all adults", "German, 50 kHz"), ("SVD (matched)", "SVD, matched", "German, 50 kHz"), ("VOICED (all adults)", "VOICED, all adults", "Italian, 8 kHz"), ("VOICED (matched)", "VOICED, matched", "Italian, 8 kHz"),
                       ("PVQD_44k (all adults)", "PVQD-44k, all adults", "English, 44.1 kHz"), ("PVQD_44k (matched)", "PVQD-44k, matched", "English, 44.1 kHz"), ("PVQD_PT (all adults)", "PVQD-PT, all adults", "English, 25 kHz")]:
    r_ = tpi.loc[key]; trows.append([nm, lang, f"{int(r_.n_dysphonic)}/{int(r_.n_normal)}", f"{r_.age_dys_mean:.1f} ({r_.age_dys_sd:.1f})", f"{r_.age_norm_mean:.1f} ({r_.age_norm_sd:.1f})", f"{r_.female_dys_pct:.0f}/{r_.female_norm_pct:.0f}", f"{r_.age_smd:.2f}"])
TABB("<b>Table 1.</b> Cohorts used in the analysis", ["Cohort", "Language, sampling rate", "Dysphonic/normal, n", "Age, dysphonic, y, mean (SD)", "Age, normal, y, mean (SD)", "Female, dysphonic/normal, %", "Age SMD"], trows, [1.25, 1.1, 0.8, 0.95, 0.95, 0.9, 0.55],
     "SD, standard deviation; SMD, standardized mean difference of age (dysphonic minus normal, pooled SD). PVQD-PT was not matched because age was already balanced.")
P("Window selection met the steadiness criteria at level 0 for all but a small number of recordings: 10 PVQD windows (all dysphonic) and 53 of 594 matched SVD windows (31 pathological and 22 healthy) used a fallback level, as did one VOICED window. Removing these windows changed no AUC by more than 0.01 (Supplementary Table S3).")
H2("Age and sex explain most of the apparent accuracy in naive evaluation")
P(f"Table 1 shows how large the age gap is in SVD, and Figure 2a shows what it does to performance. On all {int(s_all.n_dysphonic + s_all.n_normal):,} adult SVD recordings, age and sex alone reached an AUC of {f2(age_nv)}, higher than Praat ({f2(praat_nv)}), Praat plus MFCC ({f2(nvd[('SVD','praat+mfcc')])}) or any of the single embedding layers examined ({f2(nvd[('SVD','wavlm_L6')])}\u2013{f2(w2v_nv)}). In the age- and sex-matched set the same demographic model fell to {f2(age_matched)}, which isolates a shortcut worth {age_nv - age_matched:.2f} AUC units, while Praat fell to {f2(mpr['praat'])} and wav2vec 2.0 layer 1 to {f2(pwv('SVD_matched', 'wav2vec2', 1))}. Part of the decline in the voice features reflects the smaller matched set (594 against {int(s_all.n_dysphonic + s_all.n_normal):,} recordings), and the age-and-sex row is the cleaner measure of the shortcut itself. In PVQD-PT, where age was balanced and no matching was applied, the two analysis paths agreed within 0.03.")
P(f"Mixing the four domains at random widened the gap further (Figure 2b). With 1,921 pooled recordings, age and sex gave an AUC of {f2(pool_age)}, Praat {f2(pool_praat)} and wav2vec 2.0 layer 1 {f2(pool_w2v)}, and a model that knew only the corpus of origin reached {f2(nvd[('POOLED_random_split','domain_only')])}. Under leave-one-corpus-out testing, age and sex fell to {f2(mwb['age_sex'][0])} ({f2(mwb['age_sex'][1])}\u2013{f2(mwb['age_sex'][2])}), which is close to chance, while Praat ({f2(mwb['praat'][0])}) lost far less.")
FIGB(FIG / "Figure2_inflation.png", f"<b>Figure 2.</b> Demographic shortcut and evaluation inflation. (a) Within-corpus AUC in SVD on all adult recordings (n = 1,529, orange diamonds) and on the age- and sex-matched set (n = 594, blue circles) for six feature sets. (b) AUC (wideband) under random splitting of the four pooled domains (n = 1,921, orange) and under leave-one-corpus-out testing (blue; macro average over three corpora) for age and sex, Praat, Praat plus MFCC and a self-supervised embedding (wav2vec 2.0 layer 1 in the pooled split; best layer chosen without the held-out corpus in leave-one-corpus-out testing). Dashed lines mark chance (0.5). MFCC, mel-frequency cepstral coefficients; SSL, self-supervised learning.")
H2("Leave-one-corpus-out performance")
P(f"Table 2 and Figure 3a give the macro AUC for held-out corpora. In the wideband variant, Praat reached {ciS(mwb['praat'])}, MFCC {ciS(mwb['mfcc'])}, Praat plus MFCC {ciS(mwb['praat+mfcc'])} and the best embedding with target-blind layer selection {ciS(mwb['SSL any (selected)'])}. The 8 kHz-limited variant gave very similar values ({f2(mbl['praat'][0])}, {f2(mbl['praat+mfcc'][0])} and {f2(mbl['SSL any (selected)'][0])}, respectively), so bandwidth alone did not create or remove the pattern. The paired difference between the best embedding and Praat was {HARD['d_ssl_praat_wb'][0]} ({HARD['d_ssl_praat_wb'][1]} to {HARD['d_ssl_praat_wb'][2]}) in the wideband variant and {HARD['d_ssl_praat_bl'][0]} ({HARD['d_ssl_praat_bl'][1]} to {HARD['d_ssl_praat_bl'][2]}) in the bandlimited variant. None of the individual encoders with selected layers differed convincingly from Praat either; the largest upper confidence limit of any paired difference was {HARD['max_upper']}. The hypothesis that embeddings would outperform classical features was therefore not supported.")
P(f"Layer choice mattered. A fixed middle layer of wav2vec 2.0 (layer 6) reached only {ciS(mwb['wav2vec2 L6 (fixed)'])}, which is {mwb['praat'][0] - mwb['wav2vec2 L6 (fixed)'][0]:.2f} AUC units below Praat in the wideband variant. The layers selected without the target corpus were early: for the wideband variant, {lay(w['SVD'])} for SVD, {lay(w['VOICED'])} for VOICED, and {lay(w['PVQD44k'])} for both PVQD sites; for the bandlimited variant, {lay(b8['SVD'])} for both SVD and VOICED and {lay(b8['PVQD44k'])} for both PVQD sites.")
mrows = [("age_sex", "Age and sex"), ("praat", "Praat"), ("mfcc", "MFCC"), ("praat+mfcc", "Praat plus MFCC"), ("wav2vec2 (layer selected)", "wav2vec 2.0, selected layer"), ("hubert (layer selected)", "HuBERT, selected layer"),
         ("wavlm (layer selected)", "WavLM, selected layer"), ("SSL any (selected)", "Best self-supervised model, selected layer"), ("wav2vec2 L6 (fixed)", "wav2vec 2.0, fixed layer 6")]
TABB("<b>Table 2.</b> Leave-one-corpus-out macro AUC (95% bootstrap confidence interval)", ["Feature set", "Wideband (16 kHz)", "8 kHz-limited"], [[nm, ciS(mwb[k]), ciS(mbl[k])] for k, nm in mrows], [3.2, 1.7, 1.7],
     "Macro AUC is the mean of SVD, VOICED and the mean of the two PVQD sites. Selected layers were chosen from transfer among the training corpora only. MFCC, mel-frequency cepstral coefficients.")
def per(var, k, t): return ciS(L(var, k, t))
trow3 = []
for k, nm in [("age_sex", "Age and sex"), ("praat", "Praat"), ("praat+mfcc", "Praat plus MFCC"), ("SSL any (selected)", "Best SSL, selected layer")]:
    trow3.append([nm] + [per("wb16k", k, t) for t in (S, V, Q4, QP)])
P(f"Performance varied more across held-out corpora than across feature sets (Table 3, Figure 3b). SVD was the hardest target for every voice feature (best SSL {f2(L('wb16k','SSL any (selected)',S)[0])}), whereas the two PVQD sites reached {f2(L('wb16k','SSL any (selected)',Q4)[0])} and {f2(L('wb16k','SSL any (selected)',QP)[0])} and VOICED, the smallest target, had a wide interval ({ciS(L('wb16k','SSL any (selected)',V))}). Pairwise transfer showed the same dependence on the training corpus (Supplementary Figure S1). A VOICED-trained Praat plus MFCC model, built from only 96 recordings, transferred to PVQD-44k better (AUC 0.83) than a model trained on the much larger SVD set (0.63), which suggests that how a corpus defines its labels matters more than its size.")
TABB("<b>Table 3.</b> Leave-one-corpus-out AUC for each held-out corpus, wideband variant (95% bootstrap confidence interval)", ["Feature set", "SVD", "VOICED", "PVQD-44k", "PVQD-PT"], trow3, [1.7, 1.2, 1.2, 1.2, 1.2],
     "SSL, self-supervised learning. Layers selected without the held-out corpus: see text. PVQD sites are scored separately.")
FIGB(FIG / "Figure3_LOCO.png", "<b>Figure 3.</b> Leave-one-corpus-out performance. (a) Macro AUC with 95% bootstrap confidence intervals for nine feature sets in the wideband (filled circles) and 8 kHz-limited (open diamonds) variants. (b) AUC on each held-out corpus (wideband) for four feature sets. Dashed lines mark chance (0.5). SSL, self-supervised learning; MFCC, mel-frequency cepstral coefficients.")
H2("Layer profiles and corpus identity")
mb = {k: wb[k] for k in wb}
P(f"Within corpora, no layer was consistently best (Figure 4a). Averaged over the four domains, AUC peaked at layer {peak['wav2vec2'][0]} for wav2vec 2.0 ({f2(peak['wav2vec2'][1])}), layer {peak['hubert'][0]} for HuBERT ({f2(peak['hubert'][1])}) and layer {peak['wavlm'][0]} for WavLM ({f2(peak['wavlm'][1])}); all three encoders were weakest at the last layers, in line with the general pattern of upper layers specializing in linguistic content.[[r:Pasad]] The best single configuration in matched SVD reached an AUC of {f2(wb['SVD_matched'][2])} ({lay(wb['SVD_matched'][0] + '_L' + str(wb['SVD_matched'][1]))}), compared with {f2(mpr['praat+mfcc'])} for Praat plus MFCC; in VOICED, no configuration exceeded {f2(wb['VOICED_matched'][2])}, a weak result with only 48 speakers per class (Supplementary Table S1). These maxima are taken over many configurations and are optimistic.")
P(f"Embeddings also carried information about the recording corpus (Figure 4b). Among healthy speakers only (n = 297, 48, 41 and 22), the best embedding layer identified the corpus with a balanced accuracy of {f2(tab(cid_wb, best_wb))} in the wideband variant and {f2(tab(cid_bl, best_bl))} in the bandlimited variant, against a chance level of 0.25. MFCC features reached {f2(tab(cid_wb,'mfcc'))} (wideband) and {f2(tab(cid_bl,'mfcc'))} (bandlimited), Praat features {f2(tab(cid_wb,'praat'))} and {f2(tab(cid_bl,'praat'))}, and age and sex only {f2(tab(cid_wb,'age_sex'))}. Identification was strongest in the early layers and declined with depth, to {f2(cid_wb.loc['wavlm_L12','bal_acc'])} at the last WavLM layer in the wideband variant; most of the layers selected for pathology detection were also early ones. Limiting the bandwidth to 8 kHz lowered, but did not remove, corpus identification (Supplementary Table S2).")
FIGB(FIG / "Figure4_layers.png", "<b>Figure 4.</b> Layer profiles of three frozen encoders (wideband). (a) Mean within-corpus AUC for pathology detection across the four domains by transformer layer (layer 0 is the embedding output). (b) Balanced accuracy for identifying the recording corpus of healthy speakers (n = 297, 48, 41 and 22; five-fold cross-validation); the dashed line marks chance (0.25).")
H2("Dependence on severity")
sa, sb = srange("all_broad"), srange("normal_vs_mild"); sc = srange("normal_vs_mod_sev_STRICT")
n44 = sev("wb16k", "PVQD44k", "praat", "normal_vs_mod_sev_STRICT"); nPT = sev("wb16k", "PVQDPT", "praat", "normal_vs_mod_sev_STRICT")
P(f"When trained on SVD and VOICED and tested on PVQD, AUC for the broad label ranged from {f2(sa[0])} to {f2(sa[1])} across the three feature sets and two sites (Figure 5). Discrimination of normal from mild voices was weaker, with AUCs of {f2(sb[0])} to {f2(sb[1])} and lower confidence limits between 0.41 and 0.54 for the wideband variant, whereas discrimination of normal from moderate or severe voices ranged from {f2(sc[0])} to {f2(sc[1])}. The strict contrast in PVQD-44k rests on only {n44[3]} dysphonic recordings (eight moderate and one severe) and carries wide intervals; in PVQD-PT it rests on {nPT[3]} (ten moderate and ten severe). Predicted risk correlated moderately with CAPE-V severity (Spearman \u03c1 {min(rho_vals):.2f} to {max(rho_vals):.2f}, all intervals excluding zero). Restricting analyses to level-0 windows changed AUCs by 0.01 or less. No feature set was clearly superior to another on any of the three labels.")
FIGB(FIG / "Figure5_severity.png", "<b>Figure 5.</b> Severity-stratified performance on held-out PVQD sites (wideband; models trained on SVD and VOICED). AUC with 95% bootstrap confidence intervals for the broad label (all dysphonic voices versus normal), normal versus mild only, and normal versus moderate or severe (mild excluded), for Praat, Praat plus MFCC and the self-supervised embedding selected without PVQD (wav2vec 2.0 layer 1). (a) PVQD-44k. (b) PVQD-PT. Group sizes (dysphonic versus normal) are printed in each row. Dashed lines mark chance (0.5).")

# ---- Discussion
H1("Discussion")
P(f"Under a design that holds out whole corpora, matches age and sex and selects layers without the target, frozen self-supervised embeddings did not detect dysphonia better than twelve Praat measures. The macro AUCs were close to each other ({f2(mwb['praat'][0])} for Praat, {f2(mwb['praat+mfcc'][0])} for Praat plus MFCC and {f2(mwb['SSL any (selected)'][0])} for the best embedding), the paired difference was centered on zero, and a fixed middle layer was clearly worse. Two further findings qualify any claim of strong performance. In naive evaluation on SVD, age and sex alone outperformed every voice feature, and the embeddings themselves identified the corpus of healthy speakers far above chance.")
P("These results should be read next to the reports that motivated the study. The high accuracies obtained within single databases with random or augmentation-first partitions[[r:Cai,Aljarallah]] are consistent with the size of the demographic and channel effects measured here, although the present data cannot show that those studies were inflated by them. The only speaker-independent evaluation on the complete SVD that was available for comparison placed engineered features ahead of an adapted wav2vec 2.0 model and found that discrimination depends on severity and age,[[r:Mendoza]] which agrees with the severity gradient seen in PVQD and with the weak ranking of embeddings in the present study. The multicentre cohort in which fine-tuned encoders achieved the highest accuracy used a test set of 40 recordings and an age and sex imbalance acknowledged by the authors;[[r:Maniaci]] the present results concern frozen encoders and do not contradict a benefit of fine-tuning, but they show that conclusions about any encoder should be tested on corpora held out from training and on groups matched for age and sex.")
P("Several mechanisms may explain why embeddings did not help. Labels in SVD are diagnoses, and many pathological recordings are acoustically unremarkable in a sustained /a/; a ceiling then limits every feature set. Mean pooling removes temporal information that may carry instability or breathiness. The encoders were pretrained on English read speech from healthy talkers, and the layers most useful for detection were mostly early layers that also carry channel information, as the corpus-identity probe showed. Early layers may therefore offer both useful signal and a shortcut, and a classifier trained on one corpus could exploit the second without the first transferring. Perceptual labels in PVQD may follow acoustic measures more closely than diagnoses do, which could explain why VOICED-trained models transferred better to PVQD-44k than SVD-trained models and why Praat remained competitive. Automatic perceptual rating tools, which are now being compared with clinicians,[[r:Akbulut]] and the relation between cepstral measures and perceptual ratings[[r:Chowkalli]] point to the same dependence on how severity is labeled.")
P("The clinical reading of the severity analysis is cautious. Discrimination of moderate and severe dysphonia from normal voices was good for all feature sets, but that of mild dysphonia was clearly weaker, with lower confidence limits near chance in several comparisons. A sustained-vowel detector built on these features would be more suitable for flagging clearly disordered voices than for early detection of mild changes, and it would need prospective validation with matched controls before clinical use.")
P("Four practical recommendations follow. Studies of voice pathology detection should report a demographic-only baseline, because it shows how much of the performance is available without any voice information. Evaluation should include corpora that were held out from training, with groups matched on age and sex. When layers or models are chosen from many candidates, selection should be made without the test corpus. Results should be reported by severity and by corpus instead of pooled.")
P("This study has limitations. The corpora are small, especially VOICED and the PVQD sites, and the intervals are wide; differences smaller than about 0.05 AUC cannot be excluded. Corpus is confounded with language, microphone and label definition, and these effects cannot be separated with three corpora. The PVQD /a/ windows were located automatically and validated on only 12 recordings, and exclusion of recordings without a usable window was more frequent in severe voices, so PVQD severity effects may be underestimated. A planned sensitivity analysis with 0.75-second windows was abandoned, because longer windows would have excluded recordings with short steady segments, which are mostly severe, and would have introduced a further exclusion bias. Each speaker contributed one recording, so within-speaker variability was not studied. Matching reduced training sets, and part of the fall in voice-feature performance after matching reflects this. Only frozen, mean-pooled base-size encoders pretrained on English speech were examined; fine-tuning, larger or multilingual models and temporal pooling may behave differently. Sustained /a/ alone was analyzed. The strict severity label rests on few recordings in PVQD-44k. Finally, bootstrap intervals describe sampling variability of the test speakers and do not capture every source of uncertainty in model and layer selection.")
H1("Conclusions")
P("When tested on corpora that were not seen in training, with age and sex matched and layers chosen without the target, frozen self-supervised embeddings were not better than Praat measures for detecting dysphonia from sustained /a/, and all feature sets performed better for moderate and severe than for mild dysphonia. Age and sex alone can reproduce most of the apparent accuracy of naive evaluations, and early embedding layers encode the recording corpus. Reports of voice pathology detection should include demographic baselines, held-out corpora and severity-stratified results.")

# ---- back matter
H1("Acknowledgments")
P("The authors thank the creators of the Saarbr\u00fccken Voice Database, the VOICED database and the Perceptual Voice Qualities Database for making their data publicly available.")
H1("Declaration of Generative AI and AI-assisted technologies in the writing process")
P("During the preparation of this work, the authors used Claude (Anthropic) to assist with code drafting, figure generation and language editing. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.")
H1("Funding")
P("This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.")
H1("Declaration of Competing Interest")
P("The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.")
H1("Data and Code Availability")
P(f"All three databases are publicly available (SVD, VOICED through PhysioNet, and PVQD through Mendeley Data under CC BY 4.0, doi:10.17632/9dz247gnyb.4). The notebook, Python scripts, standardization logs, result tables, figures and a README that reproduces every table and figure are available at {GITHUB}. Pretrained models were obtained from the Hugging Face hub (facebook/wav2vec2-base, facebook/hubert-base-ls960, microsoft/wavlm-base).")
H1("Author Contributions")
P("Conceptualization: A1, A2. Methodology: A1, A2, A3. Software: A1. Validation: A2, A3. Formal analysis: A1. Investigation: A1, A3. Data curation: A1, A4. Writing, original draft: A1. Writing, review and editing: A2, A3, A4. Visualization: A1. Supervision: A2, A4. Project administration: A2. All authors approved the final version and agree to be accountable for the work.")

# ------------------------------------------------------------------ assemble
# pass 1: citation order (abstract has no citations)
for kind, pl in B:
    txt = pl if isinstance(pl, str) else (pl[1] if kind == "fig" else (pl[0] + " " + (pl[4] or "")))
    for m in re.finditer(r"\[\[r:([A-Za-z0-9,]+)\]\]", txt): cite_nums(m.group(1).split(","))
# title page
tp_ = para("Cross-Corpus Generalization of Speech Foundation Models for Voice Pathology Detection: A Speaker-Independent, Age-Controlled, Multi-Database Evaluation", align=WD_ALIGN_PARAGRAPH.LEFT, double=False, bold=True, indent=False, size=16, after=10)
para("First Author<sup>1</sup>, Second Author<sup>1</sup>, Third Author<sup>2</sup>, Fourth Author<sup>2,*</sup>", double=False, indent=False, size=12, after=8)
para("<sup>1</sup>Department of [Department], [University], [City], [Country]", double=False, indent=False, size=11)
para("<sup>2</sup>Department of [Department], [Institution], [City], [Country]", double=False, indent=False, size=11, after=8)
para("*Corresponding author: Fourth Author, [Department], [Institution], [Street address, postal code, city, country]. Telephone: [number]. E-mail: [e-mail address].", double=False, indent=False, size=11, after=8)
para("Running title: Cross-corpus voice pathology detection", double=False, indent=False, size=11)
para("Article type: Original research. Abstract: 300 words or fewer. Tables: 3. Figures: 5. Supplementary material: 1 file.", double=False, indent=False, size=11, after=8)
para("Conflicts of interest: none declared. Funding: none.", double=False, indent=False, size=11)
doc.add_page_break()
# abstract
para("SUMMARY", double=False, bold=True, indent=False, after=6)
for head, body in ABS:
    p = doc.add_paragraph(); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    r1 = p.add_run(head + " "); r1.bold = True; p.add_run(body)
p = doc.add_paragraph(); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
r1 = p.add_run("Key Words: "); r1.bold = True; p.add_run(KEYWORDS)
abs_words = sum(len((h + " " + b).split()) for h, b in ABS)
doc.add_page_break()
for kind, pl in B:
    if kind == "h1": h1(pl)
    elif kind == "h2": h2(pl)
    elif kind == "p": para(pl)
    elif kind == "fig": figure(*pl)
    elif kind == "tab": table(*pl)
h1("References")
for i, k in enumerate(CITE_ORDER, 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.35); p.paragraph_format.first_line_indent = Inches(-0.35); p.paragraph_format.space_after = Pt(4)
    add_runs(p, f"{i}.\u2002" + R[k], size=11)
unused = [k for k in R if k not in CITE_ORDER]
doc.core_properties.title = "Cross-Corpus Generalization of Speech Foundation Models for Voice Pathology Detection"
doc.core_properties.author = ""
out = OUT / "Manuscript_JVoice_CrossCorpus_Voice_Pathology.docx"; doc.save(out)
print("saved", out, "| abstract words:", abs_words, "| refs cited:", len(CITE_ORDER), "| unused refs:", unused)
words = sum(len(pl.split()) for k, pl in B if k == "p"); print("body words (paragraphs only):", words)
json.dump(dict(order=CITE_ORDER, abs_words=abs_words), open(OUT / "cite_order.json", "w"))
