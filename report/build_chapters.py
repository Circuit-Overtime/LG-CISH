"""Regenerate report/chapters/ and report/figures/ from paper/ (run from anywhere: python3 report/build_chapters.py)."""
import re, shutil, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
P = ROOT/'paper'; R = ROOT/'report'
main = (P/'lgcish_academic.tex').read_text()
res = (P/'lgcish_results.tex').read_text()
alg = (P/'algorithms.tex').read_text()

def between(s, start, end):
    i = s.index(start); j = s.index(end, i)
    return s[i:j]

CHAPTER_LABELS = ['sec:intro', 'sec:related', 'sec:method', 'sec:results', 'sec:conclusion']

def promote(t):
    # demote order matters: work bottom-up so we don't double-promote
    t = re.sub(r'\\section(\*?)\{', r'\\chapter\1{', t)
    t = re.sub(r'\\subsection(\*?)\{', r'\\section\1{', t)
    t = re.sub(r'\\subsubsection(\*?)\{', r'\\subsection\1{', t)
    return t

def adapt(t):
    for lab in CHAPTER_LABELS:
        t = t.replace(f'Section~\\ref{{{lab}}}', f'Chapter~\\ref{{{lab}}}')
        t = t.replace(f'\\S\\ref{{{lab}}}', f'Chapter~\\ref{{{lab}}}')
    t = re.sub(r'\bthis paper\b', 'this report', t)
    t = re.sub(r'\bThis paper\b', 'This report', t)
    t = re.sub(r'\bthe paper\b', 'the report', t)
    t = re.sub(r'\bThe paper\b', 'The report', t)
    return t

HDR = '% Auto-derived from paper/{src}. Headings promoted one level for the report.\n'

def write(name, body, src):
    (R/'chapters'/name).write_text(HDR.format(src=src) + body.strip() + '\n')

# --- Abstract (environment body + keywords) ---
abs_body = between(main, r'\begin{abstract}', r'% ----')
abs_body = abs_body.replace(r'\begin{abstract}', '').replace(r'\end{abstract}', '')
abs_body = abs_body.replace('\\noindent\n', '', 1)
write('abstract.tex', abs_body, 'lgcish_academic.tex')

# --- Chapter 1: Introduction ---
ch1 = between(main, r'\section{Introduction}', '% ============================ 2. RELATED WORK')
ch1 = ch1.replace(r'\section{Introduction}', r'\section{Introduction}')
ch1 = promote(ch1)
# rewrite the paper-organisation subsection as a report-organisation section
org_old = between(ch1, r'\section{Organisation of the paper}', '% ####')
org_new = r'''\section{Organisation of the report}\label{sec:org}
The remainder of the report is organised as follows. Related work is reviewed in
Chapter~\ref{sec:related}. The proposed methodology --- notation and shared state,
cryptographic framing, the two coding channels, and the encoding and decoding
procedures --- is developed in Chapter~\ref{sec:method}. The experimental setup,
results, robustness, steganalysis resistance, ablation, comparison, and
statistical validation are reported in Chapter~\ref{sec:results}, and the report
is concluded, together with directions for future work, in
Chapter~\ref{sec:conclusion}.

'''
ch1 = ch1.replace(org_old, org_new)
write('ch1_introduction.tex', adapt(ch1), 'lgcish_academic.tex')

# --- Chapter 2: Literature Review ---
ch2 = between(main, r'\section{Literature Review}', r'\section{Proposed Method}')
ch2 = ch2.replace(r'\begin{tabular}{@{}p{2.05cm}p{2.55cm}p{4.05cm}p{4.35cm}@{}}',
    r'\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.15\linewidth}'
    r'>{\raggedright\arraybackslash}p{0.19\linewidth}'
    r'>{\raggedright\arraybackslash}p{0.29\linewidth}'
    r'>{\raggedright\arraybackslash}p{0.30\linewidth}@{}}')
ch2 = ch2.replace('\\footnotesize\n', '\\small\n', 1)
write('ch2_literature_review.tex', adapt(promote(ch2)), 'lgcish_academic.tex')

# --- Chapter 3: Proposed Methodology ---
ch3 = between(main, r'\section{Proposed Method}', '% ============================ 4. RESULTS')
ch3 = promote(ch3).replace(r'\chapter{Proposed Method}', r'\chapter{Proposed Methodology}')
ch3 = ch3.replace(r'\input{algorithms}', r'\input{chapters/algorithms}')
write('ch3_methodology.tex', adapt(ch3), 'lgcish_academic.tex')
(R/'chapters'/'algorithms.tex').write_text(HDR.format(src='algorithms.tex') + adapt(alg))

# --- Chapter 4: Result Analysis ---
ch4 = between(res, r'\section{Experimental Results and Performance Evaluation}', r'\ifdefined\LGCISHMAIN\else' + '\n' + r'\begin{thebibliography}')
ch4 = promote(ch4).replace(r'\chapter{Experimental Results and Performance Evaluation}', r'\chapter{Result Analysis}')
write('ch4_results.tex', adapt(ch4), 'lgcish_results.tex')

# --- Chapter 5: Conclusion + Future Scope + declarations ---
ch5 = between(main, r'\section{Conclusion}', r'\begingroup')
ch5 = promote(ch5)
ch5 = ch5.replace(r'\chapter*{Acknowledgements}', r'\section*{Dataset Acknowledgement}')
ch5 = ch5.replace('this manuscript', 'this report')
ch5 = re.sub(r'\\href\{(https://[^}]*)\}\s*\{\\texttt\{[^}]*\}\}',
             lambda m: r'\url{' + m.group(1).replace('\\&', '&').replace('\\#', '#') + '}', ch5)
ch5 = re.sub(r'\\chapter\*\{', r'\\section*{', ch5)
write('ch5_conclusion.tex', adapt(ch5), 'lgcish_academic.tex')

# --- References ---
bib = between(main, r'\begin{thebibliography}{99}', r'\endgroup')
bib = bib.replace(r'\begin{thebibliography}{99}', r'\begin{thebibliography}{99}' + '\n' + r'\label{page:references}', 1)
(R/'chapters'/'references.tex').write_text(HDR.format(src='lgcish_academic.tex') + bib.strip() + '\n')

# --- Figures ---
figsrc = ROOT/'LG-COSH'/'evaluation'/'figures'
used = set(re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', main + res + alg))
for f in sorted(used):
    shutil.copy2(figsrc/f, R/'figures'/f)
print('figures copied:', sorted(used))
