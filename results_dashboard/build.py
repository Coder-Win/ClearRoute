"""Run python -m results_dashboard.build from the checkout."""
from .pages import *
from .catalog import inventory,read,enrich
from .evidence import *
import textwrap
BOOK='ClearRoute_All_Results.xlsx'
PDF='ClearRoute_Mentor_Report.pdf'
GUIDE='MENTOR_PRESENTATION_GUIDE.md'
sheets=['Overview','Cohort','Structure','Semantic','Fusion','Predictions','Calibration','SHAP','Persistence','Network','Queue','Routing','Survival','Sensitivity','Runtime','Ablation','Transfer','Verification','Findings','Inventory']
graphs=['Brier and calibration error','Duration groups and chronological split','Missingness and policy risk','Reference agreement and semantic counts','Input reduction and feature dimensions','Predicted vs observed and residuals','Interval examples and coverage','Feature importance and attribution shares','Probability reliability plot','Frozen path schematic and historical overlap','Peak-case queue and mean recovery','Mean trip time and fleet delay','Training survival curves','Decision regimes and break-even thresholds','Paired reductions by host','MoE tier error comparison','Gate status proportions','Host reproducibility','Main and high-demand savings','Inventory provenance']
def workbook(dest):
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.utils import get_column_letter
    wb=Workbook()
    wb.remove(wb.active)
    def put(name,x,src):
        ws=wb.create_sheet(name)
        ws.append([name+'   /   '+src])
        ws.merge_cells(start_row=1,end_row=1,start_column=1,end_column=max(5,len(x.columns)))
        ws.append(list(x.columns))
        for row in x.itertuples(index=False,name=None):
            ws.append([None if pd.isna(v) else v for v in row])
        ws.freeze_panes='B3'
        ws.auto_filter.ref=f'A2:{get_column_letter(len(x.columns))}{len(x)+2}'
        ws.sheet_properties.tabColor='087971'
        for row in ws.iter_rows(max_row=2):
            for c in row:
                c.fill=PatternFill('solid',fgColor='173552' if c.row==1 else '087971')
                c.font=Font(color='FFFFFF',bold=True)
        for j,col in enumerate(x,start=1):
            width=min(66,max(16,len(col)+5,x[col].astype(str).str.len().max()+2))
            ws.column_dimensions[get_column_letter(j)].width=width
        for row in ws.iter_rows(min_row=3,max_col=len(x.columns)):
            for c in row:
                if c.data_type=='f':c.data_type='s'
                if isinstance(c.value,float):c.number_format='#,##0.0000##' if abs(c.value)>=.000001 or c.value==0 else '0.000E+00'
                if isinstance(c.value,str) and len(c.value)>64:
                    c.alignment=Alignment(wrap_text=True,vertical='top')
                    ws.row_dimensions[c.row].height=60
        ws.row_dimensions[1].height=26
        ws.row_dimensions[2].height=23
    put('Executive',pd.DataFrame([(titles[i],p[5],p[6],p[2]) for i,p in enumerate(pages)],columns=['Section','Finding','Limitation','Implementation']),'ClearRoute research review')
    for i,n in enumerate(sheets):put(n,table(i),pages[i][1])
    for n,path in [('Dictionary','mentor_review/metrics'),('Improvements','mentor_review/comparisons'),('By incident','final_review/INCIDENT_VARIATION'),('By seed',S+'runs'),('Trial totals','final_review/benchmark/trials'),('Original trials',V+'benchmark/trials'),('Conditional cells',S+'persistence'),('Approach calibration',S+'route_persistence'),('Break even','final_review/replay/thresholds'),('Gate',L+'selective_status_metrics'),('Risk coverage',L+'risk_coverage'),('Queue sensitivity',D+'queue_sensitivity/means')]:
        put(n,read('reports/'+path+'.csv'),path)
    wb.save(dest/BOOK)

def fmt(v):
    if pd.isna(v):return '—'
    if isinstance(v,float):return f'{v:,.6g}'
    return str(v)
def highlights(i):
    x=focus(i,table(i))
    if i in (0,8,12):x=x[x.method.isin(['v2','KM-Recent','KM-Global'])]
    if i==11:x=x[x.method.isin(['status','v2','oracle'])]
    if i==14:x=x[x.host=='Windows']
    if i==18:x=x[x.method.isin(['status','v2','KM-Recent'])]
    if i==3:x=x.drop(columns=['LLM_F1 (Proposed)','Improvement (TFIDF to LLM)'])
    return ' · '.join(', '.join(str(k)+' '+fmt(v) for k,v in row.items()) for row in x.iloc[:3,:3].to_dict('records'))
def guide(dest):
    lines=['# ClearRoute | Mentor walkthrough','Run `python -m streamlit run app_research_results.py` from the project root. Open Presentation first. Switch to Detailed research for matched contrasts and source downloads.','**10 minutes** — 00 and 01 (1 min), 05 and 06 (2 min), 08 and 09 (2 min), 11 and 13 (2 min), 14 (1 min), 18 and 19 (2 min).','**30 minutes** — Spend one minute per section, then two extra minutes each on 05, 08, 11, 13 and 14. Use the detailed comparison filters during these stops.']
    for i,p in enumerate(pages):
        lines.extend(['## '+titles[i],f'Open **{sheets[i]}** in the workbook or this sidebar section. Show {graphs[i].lower()}.',highlights(i),p[5],'**Spoken explanation** — '+speech(i),'**Likely question** — '+p[3]+' '+p[4]+' '+p[6],f'Source — `{p[1]}`'])
    (dest/GUIDE).write_text('\n\n'.join(lines),encoding='utf8')

def pdf(dest):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from matplotlib import get_data_path
    for k,tail in [('Reg',''),('Bold','-Bold')]:
        pdfmetrics.registerFont(TTFont(k,str(Path(get_data_path())/'fonts/ttf'/('DejaVuSans'+tail+'.ttf'))))
    c=Canvas(str(dest/PDF),pagesize=(640,875))
    c.setTitle('ClearRoute | Research evidence')
    navy='#173552';teal='#087971'
    def line(y,s,size=10,font='Reg',color=navy,x=36,width=568):
        assert 20<=y<=860
        assert pdfmetrics.stringWidth(s,font,size)<=width+1,(s,width)
        c.setFont(font,size);c.setFillColor(color);c.drawString(x,y,s)
    def wrap(y,s,size=10):
        chunk=''
        for word in s.split():
            if pdfmetrics.stringWidth(chunk+' '+word,'Reg',size)>565:
                line(y,chunk,size);chunk='';y-=14
            chunk=(chunk+' '+word).strip()
        line(y,chunk,size)
        return y-20
    def head(n):
        line(840,'CLEARROUTE    /    RESEARCH EVIDENCE                                     FYP   •   RECORDED RESULTS',10,'Bold',teal)
        line(26,f'ClearRoute    /    Companion workbook     •     {BOOK}                                    {n:02}',9)
    head(1)
    line(775,'What changes the route?',32,'Bold')
    wrap(735,pages[0][5]+' Use the companion workbook for full precision, case filters and source references.',12)
    line(665,'Contents',18,'Bold',teal)
    for i,title in enumerate(titles):
        y=630-i*28
        line(y,title,11)
        line(y,str(i+2),11,'Bold',teal,570,40)
        c.linkRect('',str(i),(36,y-3,605,y+14),relative=0)
    c.showPage()
    for i,p in enumerate(pages):
        c.bookmarkPage(str(i));c.addOutlineEntry(titles[i],str(i))
        head(i+2)
        line(799,titles[i],17,'Bold')
        line(767,p[3],11,'Bold',teal)
        y=wrap(746,p[4],9)
        assert wrap(y,context(i),8)>660, i
        c.drawImage(str(OUT/f'{i:02}.png'),36,509,width=568,height=176,preserveAspectRatio=True)
        x=focus(i,table(i))
        if i==3:x=x.drop(columns=['LLM_F1 (Proposed)','Improvement (TFIDF to LLM)'])
        if i==4:x=x.assign(file=x.file.str.replace('_table','').str.replace('us_accidents_','').str.replace('.parquet',''))
        if i==16:x=x.assign(gate_mode=x.gate_mode.str.split('_').str[0])
        if i in (14,17):x=x[['method','host','paired_pct']]
        x=x.iloc[:8,:4]
        line(492,f'Selected rows    /    Full worksheet   {sheets[i]}    /    {len(table(i)):,} source rows',9,'Bold',teal)
        w=568/len(x.columns)
        for j,row in enumerate([list(x.columns)]+x.values.tolist()):
            y=464-j*21
            c.setFillColor(navy if not j else '#e9f3f4' if j%2 else '#f6f9fb')
            c.rect(36,y-5,568,20,stroke=0,fill=1)
            for k,value in enumerate(row):
                s=fmt(value)
                font='Reg' if j else 'Bold'
                size=min(9,(w-10)/max(.001,pdfmetrics.stringWidth(s,font,1)))
                assert size>=6.5,(i,s,size)
                line(y,s,size,font,navy if j else '#ffffff',40+w*k,w-6)
        y=wrap(253,p[5],11)
        y=wrap(y-6,'Limit   /   '+p[6])
        y=wrap(y-6,p[7] or graphs[i])
        assert y>89
        line(78,'Evidence    /    '+p[1],9,'Bold',teal)
        line(55,'Source    /    '+p[2],9)
        c.showPage()
    c.save()
def build():
    OUT.mkdir(exist_ok=True)
    inv,metrics=inventory()
    inv=enrich(inv)
    for frame,name in [(inv,'inventory'),(metrics,'metrics'),(contrasts(),'comparisons')]:frame.to_csv(OUT/(name+'.csv'),index=False)
    figures()
    guide(OUT)
    pdf(OUT)
    workbook(OUT)
if __name__=='__main__':build()




