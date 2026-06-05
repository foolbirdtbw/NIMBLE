from pathlib import Path
import re
path = Path('NIMBLE_Resoponse_viewers/Response_to_Reviewers.tex')
old = path.read_text(encoding='utf-8')
body = old[old.index(r'\section*{Point-by-Point Response to Reviewer \#1}'):]
body = body.replace(r'\section*{Point-by-Point Response to Reviewer \#1}', r'\section*{Response to Reviewer 1}')
body = body.replace(r'\section*{Point-by-Point Response to Reviewer \#2}', r'\section*{Response to Reviewer 2}')
body = body.replace(r'\reviewercomment{\textbf{Reviewer \#1 Recommendation:} Major Revision}', r'\comment{Recommendation.}{Major Revision}')
body = body.replace(r'\reviewercomment{\textbf{Reviewer \#2 Recommendation:} Major Revision}', r'\comment{Recommendation.}{Major Revision}')
body = re.sub(r'\\subsubsection\*\{([^}]+)\}\s*\n\s*\\reviewercomment\{([\s\S]*?)\}\s*\n\s*\\responsehead', lambda m: r'\comment{' + m.group(1) + r'.}{' + m.group(2).strip() + '}' + '\n\n' + r'\response', body)
body = re.sub(r'\\reviewercomment\{([\s\S]*?)\}\s*\n\s*\\responsehead', lambda m: r'\comment{Comment.}{' + m.group(1).strip() + '}' + '\n\n' + r'\response', body)
body = re.sub(r'\\changeshead\s*\n\s*\\begin\{itemize\}([\s\S]*?)\\end\{itemize\}', lambda m: r'\revtitle{Revision in manuscript: corresponding revised locations}' + '\n' + r'\begin{revision}' + '\n' + r'\begin{itemize}' + m.group(1) + r'\end{itemize}' + '\n' + r'\end{revision}', body)
body = body.replace(r'\responsehead', r'\response')
body = body.replace(r'\changeshead', r'\revtitle{Revision in manuscript: corresponding revised locations}')

preamble = r'''
\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amsfonts,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{tabularx}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{longtable}
\usepackage{hyperref}
\usepackage{parskip}
\hypersetup{colorlinks=true, linkcolor=blue, urlcolor=blue}

\definecolor{revgreen}{RGB}{0,120,0}

\newcommand{\comment}[2]{%
  \vspace{8pt}
  \noindent\textbf{#1 Comments:} \textit{#2}\par
}
\newcommand{\response}{\noindent\textbf{Response:} }
\newcommand{\revtitle}[1]{\vspace{4pt}\noindent\textbf{\textcolor{revgreen}{#1}}\par}
\newenvironment{revision}{\begingroup\color{revgreen}\small}{\par\endgroup}
\newcommand{\divider}{\vspace{6pt}\noindent\rule{\linewidth}{0.4pt}\vspace{6pt}}

\newcommand{\manuscriptid}{COSE-D-26-01825}
\newcommand{\papertitle}{NIMBLE: Denoising GraphSAGE Autoencoder for Intrusion Detection within Provenance Graphs}

\setlist[itemize]{leftmargin=1.5em}
\setlist[enumerate]{leftmargin=1.5em}

\title{\textbf{Response to Reviewer Comments}\\[4pt]
\large \papertitle}
\author{}
\date{}

\begin{document}
\maketitle

\noindent\textbf{Manuscript:} \manuscriptid\\
\textbf{Journal:} Computers \& Security\\
\textbf{Decision:} Major Revision

\vspace{8pt}
\noindent Dear Editors and Reviewers:

Thank you for your letter and for the reviewers' constructive comments concerning our manuscript entitled ``\papertitle''. These comments are valuable and helpful for improving the clarity, rigor, and reproducibility of our work. We have studied the comments carefully and revised the manuscript accordingly.

The main corrections in the paper and the responses to the reviewers' comments are as follows. The reviewer comments are quoted first, our responses are in black, and the manuscript revisions are shown in green.

\begin{enumerate}
    \item \textbf{Claim calibration.} We substantially narrowed the ``label-free'' and ``lightweight'' claims. The manuscript now states that NIMBLE performs benign-only representation pretraining and benign-only detector fitting, while hyperparameter sensitivity analyses and thresholded final metrics use labeled evaluation data retrospectively.
    \item \textbf{Methodological transparency.} We added explicit caveats for cross-paper runtime comparisons, clarified heterogeneous baseline settings, and reported downstream iForest settings and threshold-selection details.
    \item \textbf{Numerical and presentation corrections.} We corrected F1-score inconsistencies, revised table captions, moved crowded sensitivity figures to supplementary figures, and prepared a blind-review manuscript version.
    \item \textbf{Architectural clarification and new ablations.} We added reviewer-requested experiments for Gaussian corruption vs. mask-token corruption vs. no corruption, global vs. type-aware pooling, and representation readout, with five-seed reporting where applicable.
\end{enumerate}

\divider

'''.lstrip()
path.write_text(preamble + body, encoding='utf-8')
