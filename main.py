import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from typing import List, Dict
import json
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

load_dotenv()

class ClassificadorFeedback:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def classificar_sentimento(self, feedback: str) -> Dict:
        """Classifica sentimento e extrai temas de um feedback"""

        system_prompt = """Você é um analista de feedback educacional especializado.
Sua tarefa é classificar o sentimento e extrair temas de avaliações de cursos.

INSTRUÇÕES:
1. Classifique o sentimento geral como: positivo, neutro ou negativo
2. Identifique até 3 temas principais mencionados
3. Extraia sugestões de melhoria (se houver)
4. Avalie a intensidade do sentimento (1-5)

CATEGORIAS DE TEMAS POSSÍVEIS:
- Qualidade do conteúdo
- Didática do professor
- Infraestrutura
- Material didático
- Carga horária
- Atividades práticas
- Avaliações
- Outros

FORMATO DE SAÍDA: JSON estruturado.
"""

        user_prompt = f"""Analise o seguinte feedback de curso:

FEEDBACK: """{feedback}"""

Retorne um JSON com:
{{
    "sentimento": "positivo|neutro|negativo",
    "intensidade": 1-5,
    "temas": ["tema1", "tema2"],
    "sugestoes": ["sugestao1"] ou [],
    "palavras_chave": ["palavra1", "palavra2"]
}}
"""

        response = self.client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.3
        )

        return json.loads(response.choices[0].message.content)

    def processar_lote(self, df: pd.DataFrame, coluna_feedback: str) -> pd.DataFrame:
        """Processa um DataFrame com múltiplos feedbacks"""

        resultados = []
        total = len(df)

        print(f"Processando {total} feedbacks...")

        for idx, row in df.iterrows():
            feedback = row[coluna_feedback]

            try:
                analise = self.classificar_sentimento(feedback)
                resultados.append({
                    'feedback_original': feedback,
                    'sentimento': analise['sentimento'],
                    'intensidade': analise['intensidade'],
                    'temas': ', '.join(analise['temas']),
                    'sugestoes': ', '.join(analise.get('sugestoes', [])),
                    'palavras_chave': ', '.join(analise.get('palavras_chave', []))
                })

                if (idx + 1) % 10 == 0:
                    print(f"   Processados: {idx + 1}/{total}")

            except Exception as e:
                print(f"   ⚠️ Erro no feedback {idx}: {e}")
                resultados.append({
                    'feedback_original': feedback,
                    'sentimento': 'erro',
                    'intensidade': 0,
                    'temas': '',
                    'sugestoes': '',
                    'palavras_chave': ''
                })

        return pd.DataFrame(resultados)

    def gerar_insights(self, df_analise: pd.DataFrame) -> Dict:
        """Gera estatísticas e insights do conjunto de feedbacks"""

        insights = {
            'total_feedbacks': len(df_analise),
            'distribuicao_sentimentos': df_analise['sentimento'].value_counts().to_dict(),
            'intensidade_media': df_analise['intensidade'].mean(),
            'temas_mais_citados': self._contar_temas(df_analise),
            'principais_sugestoes': self._extrair_sugestoes(df_analise)
        }

        return insights

    def _contar_temas(self, df: pd.DataFrame, top_n: int = 5) -> Dict:
        """Conta os temas mais mencionados"""
        todos_temas = []
        for temas_str in df['temas']:
            if pd.notna(temas_str) and temas_str:
                todos_temas.extend([t.strip() for t in temas_str.split(',')])

        contador = Counter(todos_temas)
        return dict(contador.most_common(top_n))

    def _extrair_sugestoes(self, df: pd.DataFrame, top_n: int = 5) -> List[str]:
        """Extrai as sugestões mais relevantes"""
        sugestoes = []
        for sug_str in df['sugestoes']:
            if pd.notna(sug_str) and sug_str:
                sugestoes.extend([s.strip() for s in sug_str.split(',')])

        # Remove duplicatas mantendo ordem
        return list(dict.fromkeys(sugestoes))[:top_n]

    def visualizar_resultados(self, df_analise: pd.DataFrame, insights: Dict):
        """Cria visualizações dos resultados"""

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Distribuição de Sentimentos
        sentimentos = pd.Series(insights['distribuicao_sentimentos'])
        cores = {'positivo': '#2ecc71', 'neutro': '#f39c12', 'negativo': '#e74c3c'}
        axes[0, 0].pie(sentimentos.values, labels=sentimentos.index, autopct='%1.1f%%',
                       colors=[cores.get(s, '#95a5a6') for s in sentimentos.index])
        axes[0, 0].set_title('Distribuição de Sentimentos', fontsize=14, fontweight='bold')

        # 2. Intensidade por Sentimento
        df_analise.boxplot(column='intensidade', by='sentimento', ax=axes[0, 1])
        axes[0, 1].set_title('Intensidade por Sentimento', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Sentimento')
        axes[0, 1].set_ylabel('Intensidade (1-5)')

        # 3. Temas Mais Citados
        temas = pd.Series(insights['temas_mais_citados'])
        temas.sort_values().plot(kind='barh', ax=axes[1, 0], color='#3498db')
        axes[1, 0].set_title('Top 5 Temas Mencionados', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Frequência')

        # 4. Métrica Resumo
        axes[1, 1].axis('off')
        resumo_text = f"""
        RESUMO EXECUTIVO

        Total de Feedbacks: {insights['total_feedbacks']}

        Intensidade Média: {insights['intensidade_media']:.2f}/5

        Sentimento Predominante: 
        {max(insights['distribuicao_sentimentos'], 
             key=insights['distribuicao_sentimentos'].get)}

        Principais Sugestões:
        {chr(10).join([f"• {s[:40]}..." for s in insights['principais_sugestoes'][:3]])}
        """
        axes[1, 1].text(0.1, 0.5, resumo_text, fontsize=11, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()
        plt.savefig('analise_feedbacks.png', dpi=300, bbox_inches='tight')
        print("\n✅ Gráfico salvo: analise_feedbacks.png")


# Exemplo de uso
if __name__ == "__main__":
    classificador = ClassificadorFeedback()

    # Dados de exemplo
    feedbacks_exemplo = pd.DataFrame({
        'feedback': [
            "O curso foi excelente! O professor domina muito o conteúdo e as aulas práticas ajudaram bastante.",
            "Conteúdo bom, mas a carga horária deveria ser maior. Faltaram mais exercícios.",
            "Muito ruim. Material desatualizado e professor despreparado.",
            "Curso regular. Alguns tópicos interessantes, mas falta organização.",
            "Adorei! Infraestrutura impecável e didática clara. Recomendo!"
        ]
    })

    # Processar
    df_resultado = classificador.processar_lote(feedbacks_exemplo, 'feedback')

    # Gerar insights
    insights = classificador.gerar_insights(df_resultado)

    print("\n📊 INSIGHTS GERADOS:")
    print(json.dumps(insights, indent=2, ensure_ascii=False))

    # Visualizar
    classificador.visualizar_resultados(df_resultado, insights)

    # Salvar resultado
    df_resultado.to_csv('feedbacks_analisados.csv', index=False, encoding='utf-8')
    print("\n✅ Resultados salvos: feedbacks_analisados.csv")
