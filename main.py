import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

class MetricsCalculator:
    """
    Classe para calcular métricas de avaliação de modelos de classificação
    baseada em uma matriz de confusão.
    """
    
    def __init__(self, confusion_matrix):
        """
        Inicializa o calculador com uma matriz de confusão 2x2
        
        Args:
            confusion_matrix: array 2x2 onde:
                [0,0] = Verdadeiros Negativos (VN)
                [0,1] = Falsos Positivos (FP)
                [1,0] = Falsos Negativos (FN)
                [1,1] = Verdadeiros Positivos (VP)
        """
        self.cm = np.array(confusion_matrix)
        self.vn = self.cm[0, 0]  # Verdadeiros Negativos
        self.fp = self.cm[0, 1]  # Falsos Positivos
        self.fn = self.cm[1, 0]  # Falsos Negativos
        self.vp = self.cm[1, 1]  # Verdadeiros Positivos
        self.total = self.vn + self.fp + self.fn + self.vp
        
    def sensibilidade(self):
        """
        Calcula a Sensibilidade (Recall/Taxa de Verdadeiros Positivos)
        Fórmula: VP / (VP + FN)
        """
        if (self.vp + self.fn) == 0:
            return 0
        return self.vp / (self.vp + self.fn)
    
    def especificidade(self):
        """
        Calcula a Especificidade (Taxa de Verdadeiros Negativos)
        Fórmula: VN / (FP + VN)
        """
        if (self.fp + self.vn) == 0:
            return 0
        return self.vn / (self.fp + self.vn)
    
    def acuracia(self):
        """
        Calcula a Acurácia
        Fórmula: (VP + VN) / N
        """
        if self.total == 0:
            return 0
        return (self.vp + self.vn) / self.total
    
    def precisao(self):
        """
        Calcula a Precisão
        Fórmula: VP / (VP + FP)
        """
        if (self.vp + self.fp) == 0:
            return 0
        return self.vp / (self.vp + self.fp)
    
    def f_score(self):
        """
        Calcula o F-score (F1-score)
        Fórmula: 2 x (Precisão x Sensibilidade) / (Precisão + Sensibilidade)
        """
        p = self.precisao()
        s = self.sensibilidade()
        if (p + s) == 0:
            return 0
        return 2 * (p * s) / (p + s)
    
    def calcular_todas_metricas(self):
        """
        Calcula todas as métricas e retorna um dicionário
        """
        return {
            'Sensibilidade (Recall)': self.sensibilidade(),
            'Especificidade': self.especificidade(),
            'Acurácia': self.acuracia(),
            'Precisão': self.precisao(),
            'F-score': self.f_score()
        }
    
    def exibir_matriz_confusao(self):
        """
        Exibe a matriz de confusão de forma organizada
        """
        print("=" * 50)
        print("MATRIZ DE CONFUSÃO")
        print("=" * 50)
        print(f"{'':>15} | Predito Negativo | Predito Positivo")
        print("-" * 50)
        print(f"{'Real Negativo':>15} | {self.vn:>15} | {self.fp:>15}")
        print(f"{'Real Positivo':>15} | {self.fn:>15} | {self.vp:>15}")
        print("-" * 50)
        print(f"\nValores da matriz:")
        print(f"VP (Verdadeiros Positivos): {self.vp}")
        print(f"VN (Verdadeiros Negativos): {self.vn}")
        print(f"FP (Falsos Positivos): {self.fp}")
        print(f"FN (Falsos Negativos): {self.fn}")
        print(f"Total de amostras: {self.total}")
    
    def exibir_metricas(self):
        """
        Exibe todas as métricas calculadas
        """
        metricas = self.calcular_todas_metricas()
        
        print("\n" + "=" * 50)
        print("MÉTRICAS DE AVALIAÇÃO")
        print("=" * 50)
        
        for metrica, valor in metricas.items():
            print(f"{metrica:>20}: {valor:.4f} ({valor*100:.2f}%)")
        
        print("\n" + "=" * 50)
        print("FÓRMULAS UTILIZADAS")
        print("=" * 50)
        print("Sensibilidade: VP / (VP + FN)")
        print("Especificidade: VN / (FP + VN)")
        print("Acurácia: (VP + VN) / N")
        print("Precisão: VP / (VP + FP)")
        print("F-score: 2 × (Precisão × Sensibilidade) / (Precisão + Sensibilidade)")
    
    def plotar_matriz_confusao(self):
        """
        Plota a matriz de confusão usando matplotlib e seaborn
        """
        plt.figure(figsize=(8, 6))
        
        # Criar labels para a matriz
        labels = np.array([['VN', 'FP'], ['FN', 'VP']])
        values = np.array([[self.vn, self.fp], [self.fn, self.vp]])
        
        # Criar anotações combinando labels e valores
        annotations = np.empty_like(labels, dtype=object)
        for i in range(labels.shape[0]):
            for j in range(labels.shape[1]):
                annotations[i, j] = f'{labels[i, j]}\n{values[i, j]}'
        
        # Plotar heatmap
        sns.heatmap(values, annot=annotations, fmt='', cmap='Blues', 
                   xticklabels=['Predito Negativo', 'Predito Positivo'],
                   yticklabels=['Real Negativo', 'Real Positivo'],
                   cbar_kws={'label': 'Número de Amostras'})
        
        plt.title('Matriz de Confusão', fontsize=16, fontweight='bold')
        plt.ylabel('Classe Real', fontsize=12)
        plt.xlabel('Classe Predita', fontsize=12)
        plt.tight_layout()
        plt.show()


def gerar_dados_exemplo():
    """
    Gera dados sintéticos para demonstração
    """
    print("GERANDO DADOS SINTÉTICOS PARA DEMONSTRAÇÃO")
    print("=" * 50)
    
    # Gerar dataset sintético
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                              n_redundant=10, n_clusters_per_class=1, 
                              random_state=42)
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                        random_state=42)
    
    # Treinar modelo
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    
    # Fazer predições
    y_pred = modelo.predict(X_test)
    
    # Gerar matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Dataset gerado com {len(X)} amostras e {X.shape[1]} features")
    print(f"Conjunto de teste: {len(X_test)} amostras")
    print(f"Modelo utilizado: Random Forest")
    
    return cm, y_test, y_pred


def comparar_com_sklearn(calculator, y_test, y_pred):
    """
    Compara os resultados calculados manualmente com os do scikit-learn
    """
    print("\n" + "=" * 50)
    print("COMPARAÇÃO COM SCIKIT-LEARN")
    print("=" * 50)
    
    # Calcular métricas com sklearn
    acc_sklearn = accuracy_score(y_test, y_pred)
    prec_sklearn = precision_score(y_test, y_pred)
    recall_sklearn = recall_score(y_test, y_pred)
    f1_sklearn = f1_score(y_test, y_pred)
    
    # Calcular especificidade manualmente (sklearn não tem função direta)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec_sklearn = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Métricas calculadas manualmente
    metricas_manual = calculator.calcular_todas_metricas()
    
    # Comparar resultados
    print(f"{'Métrica':>20} | {'Manual':>10} | {'Sklearn':>10} | {'Diferença':>12}")
    print("-" * 60)
    print(f"{'Acurácia':>20} | {metricas_manual['Acurácia']:>9.4f} | {acc_sklearn:>9.4f} | {abs(metricas_manual['Acurácia'] - acc_sklearn):>11.6f}")
    print(f"{'Precisão':>20} | {metricas_manual['Precisão']:>9.4f} | {prec_sklearn:>9.4f} | {abs(metricas_manual['Precisão'] - prec_sklearn):>11.6f}")
    print(f"{'Sensibilidade':>20} | {metricas_manual['Sensibilidade (Recall)']:>9.4f} | {recall_sklearn:>9.4f} | {abs(metricas_manual['Sensibilidade (Recall)'] - recall_sklearn):>11.6f}")
    print(f"{'Especificidade':>20} | {metricas_manual['Especificidade']:>9.4f} | {spec_sklearn:>9.4f} | {abs(metricas_manual['Especificidade'] - spec_sklearn):>11.6f}")
    print(f"{'F-score':>20} | {metricas_manual['F-score']:>9.4f} | {f1_sklearn:>9.4f} | {abs(metricas_manual['F-score'] - f1_sklearn):>11.6f}")


def exemplo_com_dados_arbitrarios():
    """
    Exemplo usando dados arbitrários definidos manualmente
    """
    print("\n" + "=" * 70)
    print("EXEMPLO COM DADOS ARBITRÁRIOS")
    print("=" * 70)
    
    # Matriz de confusão arbitrária
    # Formato: [[VN, FP], [FN, VP]]
    matriz_arbitraria = [[85, 15], [12, 88]]
    
    print("Usando matriz de confusão arbitrária:")
    print("VN=85, FP=15, FN=12, VP=88")
    
    # Criar calculador
    calc_arbitrario = MetricsCalculator(matriz_arbitraria)
    
    # Exibir resultados
    calc_arbitrario.exibir_matriz_confusao()
    calc_arbitrario.exibir_metricas()
    
    return calc_arbitrario


def main():
    """
    Função principal que executa todo o projeto
    """
    print("PROJETO: CÁLCULO DE MÉTRICAS DE AVALIAÇÃO DE APRENDIZADO")
    print("=" * 70)
    print("Este projeto demonstra o cálculo das principais métricas")
    print("para avaliação de modelos de classificação binária.")
    print("=" * 70)
    
    # 1. Exemplo com dados gerados automaticamente
    print("\n1. EXEMPLO COM DADOS GERADOS AUTOMATICAMENTE")
    cm, y_test, y_pred = gerar_dados_exemplo()
    
    # Criar calculador com os dados gerados
    calculator = MetricsCalculator(cm)
    
    # Exibir resultados
    calculator.exibir_matriz_confusao()
    calculator.exibir_metricas()
    
    # Comparar com sklearn
    comparar_com_sklearn(calculator, y_test, y_pred)
    
    # Plotar matriz de confusão
    print("\nGerando gráfico da matriz de confusão...")
    calculator.plotar_matriz_confusao()
    
    # 2. Exemplo com dados arbitrários
    calc_arbitrario = exemplo_com_dados_arbitrarios()
    
    # Plotar matriz arbitrária
    print("\nGerando gráfico da matriz de confusão arbitrária...")
    calc_arbitrario.plotar_matriz_confusao()
    
    # 3. Exemplo adicional com diferentes cenários
    print("\n" + "=" * 70)
    print("EXEMPLOS ADICIONAIS - DIFERENTES CENÁRIOS")
    print("=" * 70)
    
    cenarios = [
        {"nome": "Modelo Balanceado", "matriz": [[45, 5], [5, 45]]},
        {"nome": "Alta Precisão, Baixa Sensibilidade", "matriz": [[90, 2], [25, 38]]},
        {"nome": "Alta Sensibilidade, Baixa Precisão", "matriz": [[60, 25], [3, 62]]},
        {"nome": "Modelo com Viés", "matriz": [[20, 30], [10, 90]]}
    ]
    
    for cenario in cenarios:
        print(f"\n--- {cenario['nome']} ---")
        calc_cenario = MetricsCalculator(cenario['matriz'])
        metricas = calc_cenario.calcular_todas_metricas()
        
        print(f"Matriz: VN={calc_cenario.vn}, FP={calc_cenario.fp}, "
              f"FN={calc_cenario.fn}, VP={calc_cenario.vp}")
        
        for metrica, valor in metricas.items():
            print(f"{metrica}: {valor:.3f} ({valor*100:.1f}%)")
    
    print("\n" + "=" * 70)
    print("PROJETO CONCLUÍDO!")
    print("Todas as métricas foram calculadas usando as fórmulas especificadas:")
    print("• Sensibilidade: VP / (VP + FN)")
    print("• Especificidade: VN / (FP + VN)")
    print("• Acurácia: (VP + VN) / N")
    print("• Precisão: VP / (VP + FP)")
    print("• F-score: 2 × (Precisão × Sensibilidade) / (Precisão + Sensibilidade)")
    print("=" * 70)


if __name__ == "__main__":
    main()
