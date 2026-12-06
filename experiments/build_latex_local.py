"""Compile the manuscript using the installed TeX files, without system writes.

The host's TeX filename databases/formats may be absent even when packages are
installed. Explicit search paths and a workspace-only format avoid changing the
system installation. Ordinary Overleaf compilation needs none of this setup.
"""
from pathlib import Path
import argparse,os,subprocess

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--paper-dir',type=Path,default=ROOT/'paper')
    args=ap.parse_args()
    env=os.environ.copy();fmt=ROOT/'tmp/texformats';fmt.mkdir(parents=True,exist_ok=True)
    roots=[Path('/usr/share/texlive/texmf-dist'),Path('/usr/share/texmf'),Path('/var/lib/texmf')]
    def search(suffix):return '.:'+':'.join(str(r/suffix)+'//' for r in roots)+':'
    for key,suffix in {'TEXINPUTS':'tex','TFMFONTS':'fonts/tfm','VFFONTS':'fonts/vf',
                       'T1FONTS':'fonts/type1','ENCFONTS':'fonts/enc','TEXFONTMAPS':'fonts/map',
                       'BSTINPUTS':'bibtex/bst','BIBINPUTS':'bibtex/bib'}.items():env[key]=search(suffix)
    env['TEXFORMATS']=str(fmt)+'//:'
    maps=[Path('/usr/share/texmf/fonts/map/dvips/lm/lm.map')]
    maps+=list(Path('/usr/share/texlive/texmf-dist/fonts/map/dvips/amsfonts').glob('*.map'))
    (fmt/'pdftex.map').write_text('\n'.join(p.read_text() for p in maps))
    env['TEXFONTMAPS']=str(fmt)+'//:'+env['TEXFONTMAPS']
    if not (fmt/'pdflatex.fmt').exists():
        with (fmt/'build.log').open('w') as log:
            subprocess.run(['pdftex','-ini','-etex','-jobname=pdflatex','-progname=pdflatex',
                            '-interaction=nonstopmode','-output-directory='+str(fmt),'pdflatex.ini'],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    paper=args.paper_dir.resolve()
    cmds=[['pdflatex','-interaction=nonstopmode','-halt-on-error','paper.tex'],['bibtex','paper'],
          ['pdflatex','-interaction=nonstopmode','-halt-on-error','paper.tex'],
          ['pdflatex','-interaction=nonstopmode','-halt-on-error','paper.tex']]
    for i,cmd in enumerate(cmds):
        with (paper/f'compile_{i}.log').open('w') as log:
            subprocess.run(cmd,cwd=paper,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(paper/'paper.pdf')

if __name__=='__main__':main()
