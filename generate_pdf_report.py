"""
Generates publication-grade PDF version of the technical report using ReportLab.
Includes styling, tables, formatted text, and embedded figures.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether, HRFlowable
)

def build_pdf_report():
    pdf_path = "relatorio_tecnico.pdf"
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1b4f72'),
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#566573'),
        spaceAfter=12
    )

    h1_style = ParagraphStyle(
        'H1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#1b4f72'),
        spaceBefore=12,
        spaceAfter=6
    )

    h2_style = ParagraphStyle(
        'H2',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor('#2874a6'),
        spaceBefore=8,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=6
    )

    callout_style = ParagraphStyle(
        'Callout',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#154360'),
        backColor=colors.HexColor('#ebf5fb'),
        borderColor=colors.HexColor('#2980b9'),
        borderWidth=1,
        borderPadding=8,
        spaceBefore=6,
        spaceAfter=8
    )

    table_header_style = ParagraphStyle(
        'TH',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=9.5,
        textColor=colors.white,
        alignment=1
    )

    table_cell_style = ParagraphStyle(
        'TC',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9,
        textColor=colors.HexColor('#2c3e50'),
        alignment=1
    )

    story = []

    # Title & Header
    story.append(Paragraph("Aprendizado Semissupervisionado na Classificação da Potabilidade da Água", title_style))
    story.append(Paragraph("<b>UNESP — Mestrado</b> &nbsp;|&nbsp; <b>Disciplina:</b> Mineração de Dados &nbsp;|&nbsp; <b>Atividade 2</b>", subtitle_style))
    story.append(Paragraph("<b>Autores:</b> Eduardo Lázaro e Bruno Pavan &nbsp;|&nbsp; <b>Professora:</b> Veronica", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1b4f72'), spaceBefore=2, spaceAfter=10))

    # Research Question Callout
    story.append(Paragraph(
        "<b>Pergunta Central de Pesquisa:</b> <i>\"Como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?\"</i>",
        callout_style
    ))

    # 1. Introdução
    story.append(Paragraph("1. Introdução e Contexto", h1_style))
    story.append(Paragraph(
        "O acesso à água potável constitui a Meta 6 dos Objetivos de Desenvolvimento Sustentável da ONU. "
        "Enquanto sensores modernos permitem registrar continuamente grandezas físico-químicas da água (pH, turbidez, sólidos dissolvidos), "
        "a confirmação de potabilidade exige ensaios microbiológicos e espectrométricos dispendiosos. "
        "Essa assimetria gera vastas coleções de dados contínuos com <b>severa escassez de rótulos confirmados</b>. "
        "O Aprendizado Semissupervisionado (SSL) busca utilizar a estrutura geométrica dos dados não rotulados para aperfeiçoar a decisão do classificador.",
        body_style
    ))

    # 2. Metodologia Experimental
    story.append(Paragraph("2. Metodologia e Protocolo Livre de Vazamento", h1_style))
    story.append(Paragraph(
        "O protocolo experimental avaliou três técnicas metodologicamente alinhadas: <b>Baseline de Regressão Logística</b>, "
        "<b>Self-Training</b> (com estimador logístico e limiar de confiança &tau; = 0,75) e <b>Label Spreading</b> (baseado em grafo k-NN com k=7 e amortecimento &alpha; = 0,8). "
        "O dataset foi dividido em 80% treino (2.620 amostras) e 20% teste (656 amostras) com estratificação. "
        "O conjunto de teste permaneceu estritamente isolado: imputação por mediana e padronização com StandardScaler foram ajustadas exclusivamente no treino. "
        "Simularam-se cenários de 5%, 10%, 20% e 40% de dados rotulados ao longo de 5 sementes aleatórias independentes, totalizando <b>60 execuções experimentais controladas</b>.",
        body_style
    ))

    # 3. Resultados Consolidados Table
    story.append(Paragraph("3. Resultados Experimentais Consolidados (60 Execuções)", h1_style))
    
    table_data = [
        [
            Paragraph("Modelo", table_header_style),
            Paragraph("Rótulos (%)", table_header_style),
            Paragraph("Macro-F1 (Média ± Desv)", table_header_style),
            Paragraph("Acurácia Balanceada", table_header_style),
            Paragraph("Acurácia Geral", table_header_style),
            Paragraph("Pseudorrótulos", table_header_style)
        ],
        [Paragraph("Baseline (Regressão Logística)", table_cell_style), Paragraph("5%", table_cell_style), Paragraph("0,4681 ± 0,0315", table_cell_style), Paragraph("0,5097 ± 0,0223", table_cell_style), Paragraph("0,5890 ± 0,0262", table_cell_style), Paragraph("0,0", table_cell_style)],
        [Paragraph("Baseline (Regressão Logística)", table_cell_style), Paragraph("10%", table_cell_style), Paragraph("0,4418 ± 0,0433", table_cell_style), Paragraph("0,5123 ± 0,0139", table_cell_style), Paragraph("0,6055 ± 0,0066", table_cell_style), Paragraph("0,0", table_cell_style)],
        [Paragraph("Baseline (Regressão Logística)", table_cell_style), Paragraph("20%", table_cell_style), Paragraph("0,4214 ± 0,0267", table_cell_style), Paragraph("0,5119 ± 0,0104", table_cell_style), Paragraph("0,6134 ± 0,0072", table_cell_style), Paragraph("0,0", table_cell_style)],
        [Paragraph("Baseline (Regressão Logística)", table_cell_style), Paragraph("40%", table_cell_style), Paragraph("0,4045 ± 0,0251", table_cell_style), Paragraph("0,5081 ± 0,0087", table_cell_style), Paragraph("0,6134 ± 0,0049", table_cell_style), Paragraph("0,0", table_cell_style)],
        
        [Paragraph("Self-Training (Regressão Logística)", table_cell_style), Paragraph("5%", table_cell_style), Paragraph("0,4615 ± 0,0169", table_cell_style), Paragraph("0,5042 ± 0,0151", table_cell_style), Paragraph("0,5826 ± 0,0293", table_cell_style), Paragraph("2.255,8 ± 64,4", table_cell_style)],
        [Paragraph("Self-Training (Regressão Logística)", table_cell_style), Paragraph("10%", table_cell_style), Paragraph("0,4433 ± 0,0273", table_cell_style), Paragraph("0,5067 ± 0,0194", table_cell_style), Paragraph("0,5976 ± 0,0218", table_cell_style), Paragraph("2.082,4 ± 75,3", table_cell_style)],
        [Paragraph("Self-Training (Regressão Logística)", table_cell_style), Paragraph("20%", table_cell_style), Paragraph("0,4081 ± 0,0178", table_cell_style), Paragraph("0,5069 ± 0,0053", table_cell_style), Paragraph("0,6107 ± 0,0092", table_cell_style), Paragraph("1.388,2 ± 817,7", table_cell_style)],
        [Paragraph("Self-Training (Regressão Logística)", table_cell_style), Paragraph("40%", table_cell_style), Paragraph("0,4260 ± 0,0515", table_cell_style), Paragraph("0,5136 ± 0,0155", table_cell_style), Paragraph("0,6128 ± 0,0084", table_cell_style), Paragraph("221,2 ± 316,3", table_cell_style)],

        [Paragraph("<b>Label Spreading (k-NN, k=7)</b>", table_cell_style), Paragraph("5%", table_cell_style), Paragraph("<b>0,4833 ± 0,0246</b>", table_cell_style), Paragraph("0,5047 ± 0,0188", table_cell_style), Paragraph("0,5668 ± 0,0219", table_cell_style), Paragraph("—", table_cell_style)],
        [Paragraph("<b>Label Spreading (k-NN, k=7)</b>", table_cell_style), Paragraph("10%", table_cell_style), Paragraph("<b>0,4860 ± 0,0277</b>", table_cell_style), Paragraph("<b>0,5174 ± 0,0095</b>", table_cell_style), Paragraph("0,5893 ± 0,0077", table_cell_style), Paragraph("—", table_cell_style)],
        [Paragraph("<b>Label Spreading (k-NN, k=7)</b>", table_cell_style), Paragraph("20%", table_cell_style), Paragraph("<b>0,5149 ± 0,0117</b>", table_cell_style), Paragraph("<b>0,5370 ± 0,0100</b>", table_cell_style), Paragraph("0,6064 ± 0,0112", table_cell_style), Paragraph("—", table_cell_style)],
        [Paragraph("<b>Label Spreading (k-NN, k=7)</b>", table_cell_style), Paragraph("40%", table_cell_style), Paragraph("<b>0,5092 ± 0,0187</b>", table_cell_style), Paragraph("<b>0,5372 ± 0,0181</b>", table_cell_style), Paragraph("0,6116 ± 0,0201", table_cell_style), Paragraph("—", table_cell_style)],
    ]

    t = Table(table_data, colWidths=[130, 50, 95, 95, 80, 80])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1b4f72')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bdc3c7')),
        ('ROWBACKGROUNDS', (0, 1), (-1, 4), [colors.white, colors.HexColor('#f8f9f9')]),
        ('ROWBACKGROUNDS', (0, 5), (-1, 8), [colors.white, colors.HexColor('#f8f9f9')]),
        ('ROWBACKGROUNDS', (0, 9), (-1, 12), [colors.HexColor('#eafaf1'), colors.HexColor('#d4efdf')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    story.append(Paragraph("4. Comparação Pareada em Macro-F1", h1_style))
    story.append(Paragraph(
        "Como os métodos usam as mesmas sementes e amostras rotuladas em cada cenário, as diferenças em Macro-F1 foram comparadas de forma pareada. "
        "O Label Spreading venceu o baseline nas cinco repetições dos cenários de 20% e 40% de rótulos. "
        "As diferenças médias foram 0,0935 (IC 95%: 0,0566 a 0,1304) e 0,1047 (IC 95%: 0,0663 a 0,1430), respectivamente. "
        "O teste exato de sinais resultou em p=0,0625 nos dois casos; com apenas cinco pares, o resultado indica vantagem prática, mas não significância a 5%.",
        body_style
    ))

    story.append(Paragraph("5. Gráficos Comparativos de Desempenho", h1_style))
    if os.path.exists("figures/experiment_macro_f1_vs_labeled_ratio.png"):
        story.append(Image("figures/experiment_macro_f1_vs_labeled_ratio.png", width=420, height=210))
        story.append(Spacer(1, 6))
    if os.path.exists("figures/confusion_matrices_40_percent.png"):
        story.append(Paragraph("<b>Matrizes de Confusão Comparativas no Cenário com 40% de Rótulos</b>", h2_style))
        story.append(Image("figures/confusion_matrices_40_percent.png", width=460, height=138))
        story.append(Spacer(1, 6))

    story.append(Paragraph("6. Discussão e Conclusão", h1_style))
    story.append(Paragraph(
        "<b>1. Superioridade do Label Spreading:</b> O Label Spreading obteve o maior Macro-F1 em todos os cenários (0,4833 a 0,5149) "
        "e alcançou a melhor acurácia balanceada a 20% e 40% (0,5370 e 0,5372). Por ser um método não paramétrico baseado em grafos laplacianos, "
        "ele captura aglomerados locais da classe minoritária (água potável), evitando o colapso preditivo.<br/>"
        "<b>2. Colapso do Baseline e o 'Paradoxo da Acurácia':</b> Com mais dados rotulados (40%), o baseline logístico converge para a predição quase exclusiva "
        "da classe 0 (não potável). Sua acurácia sobe para 61,34% (taxa a priori), mas seu Macro-F1 desaba de 0,4681 para 0,4045, obtendo revocação de apenas 3,9% na classe potável.<br/>"
        "<b>3. Propagação de Erro no Self-Training:</b> A 5% de rótulos, o modelo absorveu mais de 2.250 pseudorrótulos enviesados, sofrendo de <i>confirmation bias</i>.<br/>"
        "<b>Resposta à Pergunta de Pesquisa:</b> A quantidade de dados rotulados influencia positivamente o <b>Label Spreading</b>, "
        "elevando seu desempenho e reduzindo a variância amostral pela metade. Para técnicas lineares (Baseline e Self-Training), "
        "o aumento de dados rotulados acelerou o colapso para a classe majoritária, demonstrando que métodos semissupervisionados baseados em variedades de grafos "
        "são a escolha superior e metodologicamente recomendada para este problema.",
        body_style
    ))

    story.append(Paragraph("7. Referências Bibliográficas", h1_style))
    story.append(Paragraph(
        "1. Chapelle, O., Schölkopf, B., & Zien, A. (2006). <i>Semi-Supervised Learning</i>. MIT Press.<br/>"
        "2. Zhou, D., et al. (2004). Learning with local and global consistency. <i>NeurIPS</i>, 16, 321–328.<br/>"
        "3. Triguero, I., et al. (2015). Self-labeled techniques for semi-supervised learning. <i>KAIS</i>, 42(2), 245–284.<br/>"
        "4. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <i>JMLR</i>, 12, 2825–2830.",
        body_style
    ))

    doc.build(story)
    print("PDF 'relatorio_tecnico.pdf' gerado com sucesso!")

if __name__ == '__main__':
    build_pdf_report()
