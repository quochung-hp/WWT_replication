"""Layouts of the generated figures. The coordinates of each \addplot are written by report/figures.py in place of
@COORD@ (in order); in the break-even figure the heights of the curve labels replace @HEIGHT@."""

CUTOFF_K = r"""
\begin{tikzpicture}
\begin{axis}[width=0.62\textwidth,height=5.6cm,xmode=log,xmin=0.05,xmax=5,ymin=0,ymax=150,
  xtick={0.0625,0.125,0.25,0.5,1,2,4},xticklabels={$\frac{1}{16}$,$\frac{1}{8}$,$\frac{1}{4}$,$\frac{1}{2}$,1,2,4},
  xlabel={$\kR=\thR/(\lambda\theta)$ (log scale)},ylabel={$c_*/\lambda$ (months of output)},label style={font=\footnotesize},tick label style={font=\scriptsize}]
\draw[densely dotted,black!60] (axis cs:0.5,0) -- (axis cs:0.5,150);
\addplot[thick,black,mark=*,mark size=1.2pt] coordinates {@COORD@};
\addplot[thick,black!50,mark=square*,mark size=1.1pt] coordinates {@COORD@};
\node[font=\scriptsize,anchor=north east] at (axis cs:4.6,114) {not yet short: writes ahead};
\node[font=\scriptsize,black!60,anchor=north east] at (axis cs:0.45,62) {already short};
\node[font=\scriptsize,black!60,anchor=south west] at (axis cs:0.52,4) {reference record};
\end{axis}
\end{tikzpicture}"""

TRANSITION = r"""\begin{tikzpicture}
\begin{axis}[name=t0,width=0.47\textwidth,height=5.2cm,xmin=2025,xmax=2100,xtick={2025,2040,2055,2070,2085,2100},xticklabel style={/pgf/number format/1000 sep=},label style={font=\footnotesize},tick label style={font=\scriptsize},ymin=80,ymax=100.5,ylabel={\% of positions},title={\footnotesize (a) Skills held in people}]
\addplot[thick,black,dashed] coordinates {@COORD@};
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black!45,dashed] coordinates {@COORD@};
\addplot[thick,black!45] coordinates {@COORD@};
\node[font=\scriptsize,anchor=west] at (axis cs:2072,98.6) {not yet short};
\node[font=\scriptsize,black!55,anchor=west] at (axis cs:2072,87.9) {already short};
\end{axis}
\begin{axis}[at={(t0.east)},anchor=west,xshift=1.6cm,name=t1,width=0.47\textwidth,height=5.2cm,xmin=2025,xmax=2100,xtick={2025,2040,2055,2070,2085,2100},xticklabel style={/pgf/number format/1000 sep=},label style={font=\footnotesize},tick label style={font=\scriptsize},xmin=2024,ymin=0,ymax=17,ylabel={\% of positions},title={\footnotesize (b) Positions filled from records}]
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black!45] coordinates {@COORD@};
\node[font=\scriptsize,black!55,anchor=south] at (axis cs:2082,14.3) {already short};
\node[font=\scriptsize,anchor=south] at (axis cs:2082,6.3) {not yet short};
\end{axis}
\begin{axis}[at={(t0.south)},anchor=north,yshift=-1.25cm,name=t2,width=0.47\textwidth,height=5.2cm,xmin=2025,xmax=2100,xtick={2025,2040,2055,2070,2085,2100},xticklabel style={/pgf/number format/1000 sep=},label style={font=\footnotesize},tick label style={font=\scriptsize},ymin=0,ymax=60,ylabel={hours of skilled output},title={\footnotesize (c) Full price of a mentor hour}]
\addplot[thick,black,dashed] coordinates {@COORD@};
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black!45,dashed] coordinates {@COORD@};
\addplot[thick,black!45] coordinates {@COORD@};
\node[font=\scriptsize,anchor=south] at (axis cs:2082,50.5) {no records};
\node[font=\scriptsize,anchor=south] at (axis cs:2082,1.5) {with records};
\end{axis}
\begin{axis}[at={(t2.east)},anchor=west,xshift=1.6cm,name=t3,width=0.47\textwidth,height=5.2cm,xmin=2025,xmax=2100,xtick={2025,2040,2055,2070,2085,2100},xticklabel style={/pgf/number format/1000 sep=},label style={font=\footnotesize},tick label style={font=\scriptsize},ymin=-6,ymax=4,ylabel={\% difference},title={\footnotesize (d) Capital and consumption per head}]
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black,densely dotted] coordinates {@COORD@};
\addplot[thick,black!45] coordinates {@COORD@};
\addplot[thick,black!45,densely dotted] coordinates {@COORD@};
\addplot[very thin,black!40,domain=2025:2100] {0};
\node[font=\scriptsize,anchor=south] at (axis cs:2070,1.75) {consumption per head};
\node[font=\scriptsize,anchor=west] at (axis cs:2064,-3.2) {capital};
\end{axis}
\end{tikzpicture}"""

PRESSURE_CURVES = r"""
\begin{tikzpicture}
\begin{axis}[name=p0,width=0.345\textwidth,height=5cm,xmin=0.8,xmax=1.3,ymin=0,ymax=140,
  xlabel={teaching pressure in 2025, $\TP_{2025}$},label style={font=\footnotesize},tick label style={font=\scriptsize},
  title={\footnotesize (a) Codification cutoff (months)}]
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black!55,dashed] coordinates {@COORD@};
\addplot[only marks,black,mark=o,mark size=1.6pt] coordinates {@COORD@};
\end{axis}
\begin{axis}[at={(p0.east)},anchor=west,xshift=1.05cm,name=p1,width=0.345\textwidth,height=5cm,xmin=0.8,xmax=1.3,ymin=0,ymax=2.8,
  xlabel={$\TP_{2025}$},label style={font=\footnotesize},tick label style={font=\scriptsize},
  title={\footnotesize (b) Value of recording (\%)}]
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black!55,dashed] coordinates {@COORD@};
\addplot[only marks,black,mark=o,mark size=1.6pt] coordinates {@COORD@};
\end{axis}
\begin{axis}[at={(p1.east)},anchor=west,xshift=1.05cm,name=p2,width=0.345\textwidth,height=5cm,xmin=0.8,xmax=1.3,ymin=40,ymax=100,
  xlabel={$\TP_{2025}$},label style={font=\footnotesize},tick label style={font=\scriptsize},
  title={\footnotesize (c) Share removed (\%)}]
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black!55,dashed] coordinates {@COORD@};
\addplot[only marks,black,mark=o,mark size=1.6pt] coordinates {@COORD@};
\end{axis}
\end{tikzpicture}"""

BREAKEVEN = r"""
\begin{tikzpicture}
\begin{axis}[name=b0,width=0.47\textwidth,height=6cm,xmode=log,ymode=log,xmin=0.9,xmax=130,ymin=0.4,ymax=300,
  xlabel={recording cost (months of output)},ylabel={break-even half-life (years)},label style={font=\footnotesize},tick label style={font=\scriptsize},
  log ticks with fixed point,xtick={1,3,9,36,120},ytick={1,5,20,100},title={\footnotesize (a) Already short}]
\fill[black!10] (axis cs:0.9,5) rectangle (axis cs:130,23);
\draw[densely dotted,black!70] (axis cs:9,0.4) -- (axis cs:9,300);
\addplot[thick,black!35] coordinates {@COORD@};
\addplot[thick,black!35,dashed] coordinates {@COORD@};
\addplot[thick,black!65] coordinates {@COORD@};
\addplot[thick,black!65,dashed] coordinates {@COORD@};
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black,dashed] coordinates {@COORD@};
\node[font=\scriptsize,anchor=south west,inner sep=1.5pt] at (axis cs:1,@HEIGHT@) {$\kR=0.25$};
\node[font=\scriptsize,anchor=south west,inner sep=1.5pt] at (axis cs:1,@HEIGHT@) {$\kR=0.5$};
\node[font=\scriptsize,anchor=south west,inner sep=1.5pt] at (axis cs:1,@HEIGHT@) {$\kR=1$};
\end{axis}
\begin{axis}[at={(b0.east)},anchor=west,xshift=1.5cm,name=b1,width=0.47\textwidth,height=6cm,xmode=log,ymode=log,xmin=0.9,xmax=130,ymin=0.4,ymax=300,
  xlabel={recording cost (months of output)},ylabel={break-even half-life (years)},label style={font=\footnotesize},tick label style={font=\scriptsize},
  log ticks with fixed point,xtick={1,3,9,36,120},ytick={1,5,20,100},title={\footnotesize (b) Not yet short}]
\fill[black!10] (axis cs:0.9,5) rectangle (axis cs:130,23);
\draw[densely dotted,black!70] (axis cs:9,0.4) -- (axis cs:9,300);
\addplot[thick,black!35] coordinates {@COORD@};
\addplot[thick,black!35,dashed] coordinates {@COORD@};
\addplot[thick,black!65] coordinates {@COORD@};
\addplot[thick,black!65,dashed] coordinates {@COORD@};
\addplot[thick,black] coordinates {@COORD@};
\addplot[thick,black,dashed] coordinates {@COORD@};
\node[font=\scriptsize,anchor=south west,inner sep=1.5pt] at (axis cs:1,@HEIGHT@) {$\kR=0.25$};
\node[font=\scriptsize,anchor=south west,inner sep=1.5pt] at (axis cs:1,@HEIGHT@) {$\kR=0.5$};
\node[font=\scriptsize,anchor=south west,inner sep=1.5pt] at (axis cs:1,@HEIGHT@) {$\kR=1$};
\end{axis}
\end{tikzpicture}"""
