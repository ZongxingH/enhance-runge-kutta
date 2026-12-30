"""Convert the bilingual sources with Pandoc 3 and python-docx."""
from pathlib import Path
import os, re, subprocess, tempfile
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

here = Path(__file__).resolve().parent
def font(style, size, bold=False):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0,0,0)
    r = style.element.get_or_add_rPr().rFonts
    r.set(qn('w:eastAsia'), 'Arial Unicode MS')
    for key in list(r.attrib):
        if 'theme' in key.lower():
            del r.attrib[key]

def three_line_table(table):
    # Word stores line widths in eighths of a point.
    def border(parent, edge, width):
        line = OxmlElement('w:' + edge)
        line.set(qn('w:val'), 'single' if width else 'nil')
        if width:
            line.set(qn('w:sz'), str(width))
            line.set(qn('w:color'), '000000')
        parent.append(line)

    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        border(borders, edge, 8 if edge in ('top', 'bottom') else 0)
    table._tbl.tblPr.insert_element_before(borders, 'w:shd', 'w:tblLayout', 'w:tblLook')
    for cell in table.rows[0].cells:
        lines = OxmlElement('w:tcBorders')
        border(lines, 'bottom', 4)
        cell._tc.get_or_add_tcPr().append(lines)


def build(name):
    text = (here/(name+'.md')).read_text()
    text = re.sub(r'\\tag\{(\d+)\}',r'\\quad (\1)',text)
    text = re.sub(r'\{\\rm (\w+)\}',r'{\\mathrm{\1}}',text)
    text = text.replace(r'\\[6pt]',r'\\')
    text = re.sub(r'!\[.*?\]\((figures/.*?)\)', r'![](\1){width=6.35in}', text)
    text = text.replace('\\text{training response to a changed input state}',r'\text{state response}')
    text = text.replace('\\text{起点解改变后的训练响应}',r'\text{state response}')
    text = text.replace('\\text{Burgers and heat (zero Dirichlet)}',r'\text{Burgers, heat}')
    text = text.replace('\\text{Allen-Cahn (periodic)}',r'\text{Allen-Cahn}')
    with tempfile.TemporaryDirectory() as tmp:
        infile = Path(tmp)/'source.md'
        infile.write_text(text)
        out = Path(tmp)/'doc.docx'
        subprocess.run([os.environ.get('PANDOC','pandoc'),'-f','markdown-implicit_figures-smart-citations','--resource-path',str(here),str(infile),'-o',str(out)],check=True)
        doc=Document(out)
    section=doc.sections[0]
    section.page_width,section.page_height=Inches(8.27), Inches(11.69)
    section.left_margin=section.right_margin=Inches(.86)
    section.top_margin=section.bottom_margin=Inches(.78)
    section.footer_distance=Inches(.34)
    footer=section.footer.paragraphs[0]
    footer.alignment=1
    num=OxmlElement('w:fldSimple')
    num.set(qn('w:instr'),'PAGE')
    footer._p.append(num)
    for key in ['Normal','Body Text','First Paragraph','Title','Heading 1','Heading 2','Compact']:
        if key not in doc.styles:continue
        st=doc.styles[key]
        size={'Title':16,'Heading 1':13,'Heading 2':11.5}.get(key,10.5)
        font(st,size,size>11)
        fmt=st.paragraph_format
        fmt.space_after=Pt(6)
        fmt.space_before=Pt(8 if size>11 else 0)
        fmt.line_spacing=1.12
        for node in st.element.xpath('./w:pPr/w:pBdr'):
            node.getparent().remove(node)
    doc.paragraphs[0].style='Title'
    for p in doc.paragraphs:
        if p.style.name in ('Heading 2', 'Heading 3'):
            p.style='Heading 1' if p.style.name=='Heading 2' else 'Heading 2'
        p.paragraph_format.widow_control=True
        if p._p.xpath('.//w:drawing'):
            p.alignment=1
            p.paragraph_format.space_before=Pt(8)
            p.paragraph_format.keep_with_next=True
        if re.match(r'^(Figure |图 |表 |Table )',p.text):
            if re.match(r'^(Table |表 )',p.text) and p.runs and p.runs[0].bold:
                p.paragraph_format.keep_with_next=True
            for r in p.runs:r.font.size=Pt(9.5)
        if p.text.startswith('['):
            p.paragraph_format.keep_together=True
            p.paragraph_format.left_indent=Pt(19)
            p.paragraph_format.first_line_indent=Pt(-19)
            for r in p.runs:r.font.size=Pt(9.5)
        if p._p.xpath('./m:oMathPara'):
            p.paragraph_format.keep_together=True
    for table in doc.tables:
        table.autofit=False
        n=len(table.columns)
        widths=[1]*n
        if n==3:widths=[.87,.7,1.65]
        if n==5:widths=[1.25,1,1,1,.78]
        if n==6:widths=[1.25,.88,1.05,1,1,1]
        if n>=7:widths[0]=.82
        for col,w in zip(table.columns,widths):col.width=Inches(6.50*w/sum(widths))
        three_line_table(table)
        for i,row in enumerate(table.rows):
            tr=row._tr.get_or_add_trPr()
            tr.append(OxmlElement('w:cantSplit'))
            if not i:tr.append(OxmlElement('w:tblHeader'))
            for cell,w in zip(row.cells,widths):
                cell.width=Inches(6.50*w/sum(widths))
                for p in cell.paragraphs:
                    fmt=p.paragraph_format
                    fmt.space_before=fmt.space_after=Pt(2)
                    fmt.line_spacing=1.0
                    fmt.keep_with_next=i<len(table.rows)-1 and (i==0 or len(table.rows)<=11)
                    p.alignment=1
                    for r in p.runs:
                        r.font.size=Pt(7.7 if n>=9 else 8.5 if n>=6 else 9)
                        if i==0:r.bold=True
    for run in doc.element.xpath('//w:r[w:t]'):
        if re.search(r'[\u3400-\u9fff]', ''.join(run.itertext())):
            run.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Arial Unicode MS')
    doc.core_properties.title=doc.paragraphs[0].text
    doc.save(here/(name+'.docx'))
    print(name,len(doc.tables),len(doc.inline_shapes),len(doc.element.xpath('//m:oMathPara')))

if __name__=='__main__':
    for stem in ('Manuscript','中文稿','Supplementary_material','中文附录','Highlights'):
        build(stem)
