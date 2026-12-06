"""Build the concise Italian evidence report from computed campaign summaries."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'output';OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont('DejaVu','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DejaVu-Bold','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
pdfmetrics.registerFontFamily('DejaVu',normal='DejaVu',bold='DejaVu-Bold',italic='DejaVu',boldItalic='DejaVu-Bold')
styles=getSampleStyleSheet()
for name,size,leading,font in [('TitleR',20,25,'DejaVu-Bold'),('HeadingR',12,17,'DejaVu-Bold'),('BodyR',9.2,13,'DejaVu'),('SmallR',7.8,11,'DejaVu'),('CellR',7.8,11,'DejaVu'),('HeadR',7.8,11,'DejaVu-Bold')]:
    styles.add(ParagraphStyle(name=name,fontName=font,fontSize=size,leading=leading,spaceAfter=7,
               textColor=colors.white if name=='HeadR' else colors.HexColor('#172554') if name in ['TitleR','HeadingR'] else colors.HexColor('#111827')))
W,H=A4;usable=W-80;story=[]

def p(t,style='BodyR'):story.append(Paragraph(t,styles[style]))
def heading(t):p(t,'HeadingR')
def table(rows,widths):
    cells=[[Paragraph(str(v),styles['HeadR' if i==0 else 'CellR']) for v in row] for i,row in enumerate(rows)]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1E3A5F')),('VALIGN',(0,0),(-1,-1),'TOP'),
               ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),6),
               ('RIGHTPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F5F9')])]))
    story.append(t);story.append(Spacer(1,8))

def main():
    facts=json.loads((ROOT/'analysis/headline_results.json').read_text())
    paired=pd.read_csv(ROOT/'analysis/paired_contrasts.csv')
    p('AI Autophagy','TitleR');p('Teoria, nuovi esperimenti e conservazione delle risposte rare - 27 novembre 2026','SmallR')
    p('<b>Esito.</b> Il progetto ora comprende un modello quantitativo che separa deriva e rumore, una distillazione residuale verificata a pari budget e una protezione delle risposte rare con garanzia matematica. La garanzia di conservazione riguarda un catalogo esplicito di completamenti e le loro probabilità iniziali.')
    heading('Il metodo e la garanzia')
    p('La distillazione residuale conserva la parte già nota della distribuzione del modello e campiona la correzione richiesta dal verificatore. Quando l’aggiornamento non contiene modifiche, il modello corrente resta identico. La correzione del campionamento usa anche l’insieme delle risposte distinte osservate e le probabilità di inclusione, senza attribuire ulteriore evidenza alle ripetizioni.')
    p('La protezione aggiuntiva conserva almeno il <b>51% della probabilità iniziale</b> di ogni completamento registrato. È applicabile a sequenze complete, con la stessa regola di terminazione usata per calcolarne la probabilità. La distribuzione corretta è una miscela del generatore corrente e di una piccola memoria di completamenti.')
    p('Ho dimostrato che questa correzione minimizza sia la divergenza KL dal modello corrente sia la massa complessivamente spostata. La massa spostata limita il possibile peggioramento di qualunque qualità compresa fra zero e uno; esiste anche un limite puntuale all’aumento della log-loss. La certificazione non si estende automaticamente ai contenuti assenti dal catalogo.')
    heading('Verifica sul pilot GPU già eseguito')
    table([['SmolLM2: filtro ripetuto','Prima','Con protezione'],
           ['Correttezza sul benchmark','96,67%','96,36%'],['Copertura rara','0%','100%'],
           ['Probabilità rara corretta assoluta','0,0324%','1,1229%']], [usable-180,90,90])
    p('La perdita di correttezza condizionata è di 0,31 punti percentuali. La massa media spostata è l’1,43%. Sono state controllate tutte le 70 predizioni finali, relative a 35 traiettorie GPU e due famiglie di prompt. Il confronto SmolLM2 originale ha due seed: i numeri sono descrittivi; la copertura garantita deriva dal vincolo dimostrato.','SmallR')
    heading('Nuovi esperimenti eseguiti autonomamente')
    table([['Campagna','Repliche','Che cosa verifica'],['Generatore neurale controllato','40 per protocollo','Correttezza, code rare, verifiche graduate e baseline con accumulo'],
           ['Transformer completo a caratteri','20 per corpus','Adattamento da Shakespeare a Melville e Bryant'],
           ['SmolLM2-135M con LoRA in uscita','20','Vocabolo completo di 49.152 token, verifiche sul token successivo']], [170,80,usable-250])
    p('Tutte le nuove esecuzioni sono state effettuate su CPU con due thread. In SmolLM2 il backbone preaddestrato è congelato; vengono addestrati 397.824 parametri dell’adattatore. Le venti repliche non sono venti pretraining indipendenti.','SmallR')
    story.append(PageBreak())
    heading('Confronto con riferimenti più forti')
    p('L’accumulo dei batch è più forte del ricampionamento che dimentica i batch precedenti. Ho quindi ripetuto il confronto preservando separatamente, per ogni contesto, le verifiche ancora valide dopo una revisione del verificatore.')
    table([['Differenza: inclusione residuale meno accumulo ordinario','Stima','Intervallo 95%'],
           ['Correttezza','+0,085 punti','[+0,041; +0,131]'],
           ['Copertura rara','+5,08 punti','[+2,73; +7,35]'],
           ['KL dal target ideale','-0,07387 nat','[-0,07581; -0,07196]']], [usable-220,95,125])
    p('Gli intervalli derivano dal bootstrap delle differenze appaiate sulle 40 repliche, non dai singoli prompt o dalle generazioni. Il vantaggio di correttezza è piccolo; quello sulla fedeltà alla distribuzione è più netto. Il cache conservativo delle sole verifiche note può avere alta correttezza ma distruggere le code: questo caso resta incluso nei risultati.')
    heading('Risultati sul modello preaddestrato')
    table([['SmolLM2-135M: loss finale','Riferimento campionato','Residuale per insieme'],
           ['Shakespeare (nat/token)','3,5564','3,5034'],['Austen (nat/token)','3,7894','3,7091']], [usable-240,120,120])
    p('Le differenze appaiate sono -0,0530 nat/token su Shakespeare, con intervallo 95% [-0,0699; -0,0369], e -0,0804 su Austen, con intervallo [-0,0971; -0,0636]. Il risultato sostiene una maggiore stabilità rispetto alla baseline campionata. La loss resta vicina a quella del modello iniziale; non dimostra un miglioramento generale rispetto al pretraining.')
    p('La sola ulteriore correzione di Rao-Blackwell non mostra un vantaggio robusto sulla loss finale rispetto alla distillazione residuale semplice. La riduzione della varianza dello stimatore è dimostrata e verificata, ma non implica automaticamente una migliore traiettoria di ottimizzazione. Questo esito è riportato nel manoscritto.')
    heading('Che cosa contiene il manoscritto')
    p('Equazioni congiunte di qualità e diversità; separazione fra deriva sistematica e rumore; stimatore residuale positivo e relativo limite di errore; correzione delle ripetizioni; pesi di inclusione e accumulo; conservazione delle sequenze complete con prove di ottimalità e limite al costo sulla qualità; protocolli, intervalli, risultati negativi e confronto con la letteratura.')
    p('Control variates, distillazione soft, Rao-Blackwell, pesi di Horvitz-Thompson e proiezioni KL sono strumenti noti. Il contributo proposto è la formulazione congiunta per l’autofagia e le garanzie sperimentate. La memoria esplicita dei completamenti è una componente del sistema: non equivale a dimostrare che i pesi della rete abbiano conservato internamente ogni informazione.')
    p('I codici, i protocolli fissati prima delle campagne, i dati pubblici, i risultati completi e i checkpoint sono inclusi nel progetto. Il notebook permette sia di ricalcolare l’analisi già disponibile sia di creare una replica separata degli esperimenti.','SmallR')
    def footer(canvas,doc):
        canvas.setFont('DejaVu',8);canvas.setFillColor(colors.HexColor('#64748B'))
        canvas.drawString(40,25,'AI Autophagy | Risultati del 27 novembre 2026');canvas.drawRightString(W-40,25,str(doc.page))
    doc=SimpleDocTemplate(str(OUT/'Risultati_Autofagia_20261127.pdf'),pagesize=A4,
          rightMargin=40,leftMargin=40,topMargin=36,bottomMargin=42,title='AI Autophagy - Teoria e risultati',author='Carlo Metta')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(OUT/'Risultati_Autofagia_20261127.pdf')

if __name__=='__main__':main()
