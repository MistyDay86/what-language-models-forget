"""Package recorded results and split checkpoints without discarding trained states."""
from pathlib import Path
import hashlib,json,shutil,zipfile

ROOT=Path(__file__).resolve().parent
DEST=ROOT.parent
DATE='20261127'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def include(path):
    rel=path.relative_to(ROOT)
    if any(part in ['tmp','__pycache__','replications'] for part in rel.parts):return False
    if path.suffix in ['.pt','.pyc','.aux','.blg','.out','.toc','.fls','.fmt']:return False
    if path.name=='FILE_MANIFEST.json':return False
    if path.name in ['pdftex.map','transformers_install.log']:return False
    if rel.parts[0]=='paper' and path.suffix=='.log':return False
    return path.is_file()

def main():
    final_pdf=ROOT/'output'/f'Autophagy_Paper_{DATE}.pdf'
    shutil.copy2(ROOT/'paper/paper.pdf',final_pdf)
    # Each archive is independent; extracting all parts overlays the project tree.
    files=sorted(ROOT.rglob('*.pt'))
    parts=[];current=[];size=0
    for path in files:
        length=path.stat().st_size
        if current and size+length>40*2**20:
            parts.append(current);current=[];size=0
        current.append(path);size+=length
    if current:parts.append(current)
    index=[];archives=[]
    for number,group in enumerate(parts,1):
        archive=DEST/f'Autophagy_Checkpoints_{number:02d}.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path in group:
                rel=str(path.relative_to(DEST));z.write(path,rel)
                index.append({'path':rel,'size':path.stat().st_size,
                              'sha256':digest(path),'archive':archive.name})
        archives.append(archive)
    (ROOT/'CHECKPOINT_INDEX.json').write_text(json.dumps(index,indent=2))
    manifest=[{'path':str(p.relative_to(ROOT)),'size':p.stat().st_size,'sha256':digest(p)}
              for p in sorted(ROOT.rglob('*')) if include(p)]
    (ROOT/'FILE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    core=DEST/f'Autophagy_Research_{DATE}.zip'
    with zipfile.ZipFile(core,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for entry in manifest:
            p=ROOT/entry['path'];z.write(p,str(p.relative_to(DEST)))
        z.write(ROOT/'FILE_MANIFEST.json',ROOT.name+'/FILE_MANIFEST.json')
    # This directory has already been independently compiled before packaging.
    export=ROOT/'tmp/overleaf'
    overleaf=DEST/f'Autophagy_Overleaf_{DATE}.zip'
    with zipfile.ZipFile(overleaf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(export.rglob('*')):
            if p.is_file() and (p.suffix in ['.tex','.bib','.bbl','.pdf'] or p.name=='README.txt'):
                if p.name!='paper.pdf':z.write(p,str(p.relative_to(export)))
    archives=[core,overleaf,*archives]
    # CRC and manifest verification of the packaged bytes, rather than filenames.
    for path in archives:
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
    with zipfile.ZipFile(core) as z:
        for entry in manifest:
            data=z.read(ROOT.name+'/'+entry['path'])
            assert len(data)==entry['size'] and hashlib.sha256(data).hexdigest()==entry['sha256']
    report={'archives':[{'name':p.name,'size':p.stat().st_size,'sha256':digest(p)} for p in archives],
            'core_files':len(manifest)+1,'checkpoints':len(index),
            'checkpoint_bytes':sum(e['size'] for e in index),
            'all_crc_and_core_manifest_checks_pass':True}
    (DEST/f'Release_Manifest_{DATE}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
