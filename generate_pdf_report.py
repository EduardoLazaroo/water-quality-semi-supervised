"""Gera a versão resumida em PDF do relatório técnico a partir dos arquivos em results/ e figures/."""

import os

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

MODEL_ORDER = [
    ("Baseline_LogisticRegression", "Baseline (Regressão Logística)"),
    ("SelfTraining", "Self-Training (Regressão Logística)"),
    ("LabelSpreading", "Label Spreading (k-NN, k=7)"),
]


def _fmt_num(value: float, decimals: int = 4) -> str:
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _scaled_image(path: str, max_width: float) -> Image:
    """Carrega imagem preservando exatamente a proporção original."""
    width, height = ImageReader(path).getSize()
    aspect = height / float(width)
    return Image(path, width=max_width, height=max_width * aspect)


def _build_summary_table(
    summary_df: pd.DataFrame,
    header_style: ParagraphStyle,
    cell_style: ParagraphStyle,
) -> Table:
    table_data = [
        [
            Paragraph("Modelo", header_style),
            Paragraph("Rótulos", header_style),
            Paragraph("Macro-F1", header_style),
            Paragraph("Acurácia balanceada", header_style),
            Paragraph("Acurácia", header_style),
            Paragraph("Pseudorrótulos", header_style),
        ]
    ]

    best_f1 = summary_df.groupby("proportion_pct")["macro_f1_mean"].max().to_dict()
    best_bal = summary_df.groupby("proportion_pct")["balanced_acc_mean"].max().to_dict()

    for model_key, model_label in MODEL_ORDER:
        subset = summary_df[summary_df["model"] == model_key].sort_values(
            "proportion_pct"
        )
        for _, row in subset.iterrows():
            prop = int(row["proportion_pct"])
            f1_txt = f"{_fmt_num(row['macro_f1_mean'])} ± {_fmt_num(row['macro_f1_std'])}"
            bal_txt = f"{_fmt_num(row['balanced_acc_mean'])} ± {_fmt_num(row['balanced_acc_std'])}"
            acc_txt = f"{_fmt_num(row['accuracy_mean'])} ± {_fmt_num(row['accuracy_std'])}"

            if abs(row["macro_f1_mean"] - best_f1[prop]) < 1e-12:
                f1_txt = f"<b>{f1_txt}</b>"
            if abs(row["balanced_acc_mean"] - best_bal[prop]) < 1e-12:
                bal_txt = f"<b>{bal_txt}</b>"

            if model_key == "LabelSpreading":
                pseudo_txt = "—"
                name_txt = f"<b>{model_label}</b>"
            elif model_key == "Baseline_LogisticRegression":
                pseudo_txt = "0,0"
                name_txt = model_label
            else:
                pseudo_txt = (
                    f"{_fmt_num(row['pseudolabels_mean'], 1)} ± "
                    f"{_fmt_num(row['pseudolabels_std'], 1)}"
                )
                name_txt = model_label

            table_data.append(
                [
                    Paragraph(name_txt, cell_style),
                    Paragraph(f"{prop}%", cell_style),
                    Paragraph(f1_txt, cell_style),
                    Paragraph(bal_txt, cell_style),
                    Paragraph(acc_txt, cell_style),
                    Paragraph(pseudo_txt, cell_style),
                ]
            )

    table = Table(table_data, colWidths=[136, 44, 92, 92, 84, 84])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b4f72")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
                ("ROWBACKGROUNDS", (0, 1), (-1, 4), [colors.white, colors.HexColor("#f8f9f9")]),
                ("ROWBACKGROUNDS", (0, 5), (-1, 8), [colors.white, colors.HexColor("#f8f9f9")]),
                ("ROWBACKGROUNDS", (0, 9), (-1, 12), [colors.HexColor("#eafaf1"), colors.HexColor("#d4efdf")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return table


def build_pdf_report() -> None:
    summary_path = os.path.join("results", "experimental_summary_metrics.csv")
    paired_path = os.path.join("results", "paired_macro_f1_comparisons.csv")

    summary_df = pd.read_csv(summary_path)
    paired_df = pd.read_csv(paired_path)

    pdf_path = "relatorio_tecnico.pdf"
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=38,
        bottomMargin=38,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16.5,
        leading=20,
        textColor=colors.HexColor("#1b4f72"),
        spaceAfter=5,
    )
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#566573"),
        spaceAfter=4,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14.5,
        textColor=colors.HexColor("#1b4f72"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#2c3e50"),
        spaceAfter=5,
    )
    callout_style = ParagraphStyle(
        "Callout",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#154360"),
        backColor=colors.HexColor("#ebf5fb"),
        borderColor=colors.HexColor("#2980b9"),
        borderWidth=0.8,
        borderPadding=7,
        spaceBefore=4,
        spaceAfter=7,
    )
    table_header_style = ParagraphStyle(
        "TH",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=9.5,
        textColor=colors.white,
        alignment=1,
    )
    table_cell_style = ParagraphStyle(
        "TC",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9,
        textColor=colors.HexColor("#2c3e50"),
        alignment=1,
    )

    ls_20 = paired_df[
        (paired_df["comparison"] == "LabelSpreading vs Baseline")
        & (paired_df["proportion_pct"] == 20)
    ].iloc[0]
    ls_40 = paired_df[
        (paired_df["comparison"] == "LabelSpreading vs Baseline")
        & (paired_df["proportion_pct"] == 40)
    ].iloc[0]

    story = [
        Paragraph(
            "Aprendizado semissupervisionado na classificação da potabilidade da água",
            title_style,
        ),
        Paragraph(
            "<b>UNESP — Mestrado</b> &nbsp;|&nbsp; <b>Disciplina:</b> Mineração de Dados &nbsp;|&nbsp; <b>Atividade 2</b>",
            subtitle_style,
        ),
        Paragraph(
            "<b>Autores:</b> Eduardo Lázaro e Bruno Pavan &nbsp;|&nbsp; <b>Professora:</b> Veronica",
            subtitle_style,
        ),
        HRFlowable(
            width="100%",
            thickness=1.2,
            color=colors.HexColor("#1b4f72"),
            spaceBefore=3,
            spaceAfter=8,
        ),
        Paragraph(
            "<b>Pergunta de pesquisa:</b> \"Como a quantidade de exemplos rotulados influencia o desempenho de diferentes técnicas semissupervisionadas na classificação da potabilidade da água?\"",
            callout_style,
        ),
        Paragraph("1. Contexto e objetivo", h1_style),
        Paragraph(
            "No monitoramento da qualidade da água, sensores físico-químicos registram continuamente variáveis como pH, turbidez e sólidos dissolvidos, enquanto a confirmação laboratorial da potabilidade tem custo e tempo elevados. "
            "Este estudo compara duas técnicas semissupervisionadas — <b>Self-Training</b> e <b>Label Spreading</b> — com um baseline supervisionado de <b>Regressão Logística</b> no dataset <i>Water Potability</i> (3.276 amostras; 60,99% não potável e 39,01% potável).",
            body_style,
        ),
        Paragraph("2. Protocolo experimental", h1_style),
        Paragraph(
            "Os dados foram divididos de forma estratificada em 80% treino (2.620 amostras) e 20% teste (656 amostras, mantidas isoladas). "
            "A imputação pela mediana e a padronização (<i>StandardScaler</i>) foram ajustadas apenas no treino. "
            "Foram simuladas quatro frações de exemplos rotulados no treino (5%, 10%, 20% e 40%) em cinco sementes (42, 101, 202, 303 e 404), totalizando 60 execuções. "
            "Em cada repetição, os três modelos receberam exatamente os mesmos exemplos rotulados. "
            "O Self-Training utilizou Regressão Logística com limiar &tau; = 0,75 (máx. 10 iterações) e o Label Spreading utilizou grafo k-NN (k = 7, &alpha; = 0,8).",
            body_style,
        ),
        Paragraph("3. Resultados consolidados (60 execuções)", h1_style),
        _build_summary_table(summary_df, table_header_style, table_cell_style),
        Spacer(1, 8),
        Paragraph("4. Comparação pareada em Macro-F1", h1_style),
        Paragraph(
            f"Nas comparações pareadas por semente contra o baseline, o Label Spreading venceu nas cinco repetições em 20% e 40% de rótulos. "
            f"As diferenças médias em Macro-F1 foram {_fmt_num(ls_20['mean_difference'])} "
            f"(IC 95%: {_fmt_num(ls_20['ci95_lower'])} a {_fmt_num(ls_20['ci95_upper'])}) em 20% e "
            f"{_fmt_num(ls_40['mean_difference'])} "
            f"(IC 95%: {_fmt_num(ls_40['ci95_lower'])} a {_fmt_num(ls_40['ci95_upper'])}) em 40%. "
            f"Como há cinco pares por cenário, o teste exato de sinais bicaudal resulta em p = {_fmt_num(ls_20['sign_test_pvalue'])}; "
            "os resultados indicam vantagem prática consistente nesses dois cenários, mas não permitem afirmar significância estatística ao nível de 5%.",
            body_style,
        ),
    ]

    f1_fig = os.path.join("figures", "experiment_macro_f1_vs_labeled_ratio.png")
    visual_header = Paragraph("5. Comparação visual", h1_style)
    if os.path.exists(f1_fig):
        story.append(
            KeepTogether([visual_header, _scaled_image(f1_fig, max_width=390), Spacer(1, 6)])
        )
    else:
        story.append(visual_header)

    cm_fig = os.path.join("figures", "confusion_matrices_40_percent.png")
    if os.path.exists(cm_fig):
        story.append(_scaled_image(cm_fig, max_width=470))
        story.append(Spacer(1, 6))

    story.extend(
        [
            Paragraph("6. Discussão e conclusão", h1_style),
            Paragraph(
                "<b>Desempenho do Label Spreading:</b> obteve o maior Macro-F1 médio nos quatro cenários (0,4833 a 0,5149) e a maior acurácia balanceada a partir de 10% (chegando a 0,5372 em 40%). "
                "Como não há correlação linear simples entre os atributos e a potabilidade (|r| &le; 0,03), a difusão local em grafo k-NN preservou melhor a detecção da classe minoritária.<br/>"
                "<b>Degradação do baseline linear:</b> ao aumentar os rótulos de 5% para 40%, a acurácia do baseline subiu de 58,90% para 61,34% (próxima da proporção da classe 0), mas o Macro-F1 caiu de 0,4681 para 0,4045. "
                "Na semente 42 em 40%, a revocação da classe potável caiu para 3,9% (10/256), e na semente 101 o modelo previu apenas a classe 0.<br/>"
                "<b>Self-Training:</b> com 5% de rótulos, incorporou em média 2.255,8 pseudorrótulos (90,6% dos não rotulados), reforçando o viés do estimador linear. Em 40%, não adicionou pseudorrótulos em três das cinco sementes.<br/>"
                "<b>Resposta à pergunta de pesquisa:</b> aumentar a proporção de rótulos beneficiou o Label Spreading até 20% (mantendo o patamar em 40%), enquanto nos modelos lineares acentuou o viés para a classe majoritária. "
                "Entre as técnicas avaliadas, o Label Spreading com grafo k-NN foi a opção mais adequada ao problema.",
                body_style,
            ),
            Paragraph("7. Referências", h1_style),
            Paragraph(
                "1. Chapelle, O., Schölkopf, B., &amp; Zien, A. (Eds.). (2006). <i>Semi-Supervised Learning</i>. MIT Press.<br/>"
                "2. Zhou, D., et al. (2004). Learning with local and global consistency. <i>NeurIPS</i>, 16, 321–328.<br/>"
                "3. Triguero, I., García, S., &amp; Herrera, F. (2015). Self-labeled techniques for semi-supervised learning. <i>KAIS</i>, 42(2), 245–284.<br/>"
                "4. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <i>JMLR</i>, 12, 2825–2830.<br/>"
                "5. Kadiwal, A. (2021). <i>Water Potability Dataset</i>. Kaggle.",
                body_style,
            ),
        ]
    )

    doc.build(story)
    print(f"PDF gerado em: {pdf_path}")


if __name__ == "__main__":
    build_pdf_report()
