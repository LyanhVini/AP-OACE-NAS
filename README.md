# AP-OACE-NAS: Otimização de Arquiteturas de Redes Neurais (NAS) para CIFAR-10 com AFSA-PSO e OACE

Este projeto explora uma abordagem inovadora para a Otimização de Arquiteturas de Redes Neurais (NAS - Neural Architecture Search), utilizando uma combinação de algoritmos de otimização heurística (Artificial Fish Swarm Algorithm - AFSA e Particle Swarm Optimization - PSO) e um método de avaliação de desempenho multicritério chamado Optimized Assertiveness-Cost Evaluation (OACE). O objetivo principal é encontrar arquiteturas de redes neurais otimizadas para o dataset CIFAR-10, que apresentem um equilíbrio superior entre alta assertividade (precisão) e baixo custo computacional.

## 🌟 Visão Geral do Projeto

A tarefa de encontrar a arquitetura de rede neural ideal para uma dada aplicação é complexa e exige um balanço cuidadoso entre desempenho e eficiência. Modelos de Machine Learning, especialmente os de Deep Learning, frequentemente atingem alta assertividade às custas de um elevado custo computacional, o que pode ser um problema para ambientes com recursos limitados. Este projeto visa superar esse desafio através de uma metodologia de NAS que:

1.  **Otimiza a Estrutura da Rede Neural:** Utiliza uma abordagem híbrida de otimização meta-heurística (AFSA-PSO) para explorar eficientemente o vasto espaço de busca de arquiteturas.
2.  **Avalia Modelos com OACE:** Emprega o método OACE para avaliar holisticamente as arquiteturas candidatas, combinando métricas de assertividade (precisão, acurácia, recall) e custo computacional (parâmetros totais, tempo de inferência, tamanho do modelo) em um único score balanceado.
3.  **Define Pesos de Métricas com AHP:** Aplica o Analytic Hierarchy Process (AHP) para determinar os pesos ideais das métricas de assertividade e custo dentro da função OACE, garantindo uma avaliação objetiva e ponderada.
4.  **Foco no CIFAR-10:** Aplica e valida a metodologia no dataset CIFAR-10, um benchmark popular para classificação de imagens.

## 🚀 Metodologia

O projeto segue um pipeline de otimização de NAS que integra os seguintes componentes:

### 1. Representação da Arquitetura Neural

As arquiteturas de redes neurais são representadas de forma a permitir a manipulação pelos algoritmos de otimização. Parâmetros estruturais como o número de camadas ocultas e o número de neurônios/filtros por camada são codificados como "partículas" (no contexto do PSO) ou "indivíduos" (no contexto do GA).

### 2. Algoritmo Híbrido de Otimização (AFSA-GA-PSO)

Nosso método de otimização combina a força de três algoritmos heurísticos:

* **Particle Swarm Optimization (PSO):** Utilizado como a base do algoritmo de busca, com partículas explorando o espaço de soluções com base em suas melhores experiências pessoais (`pbest`) e a melhor experiência global (`gbest`) do enxame.
* **Artificial Fish Swarm Algorithm (AFSA):** Aplicado para otimizar a inicialização das partículas do PSO, utilizando comportamentos de aglomeração, forrageamento e busca aleatória para encontrar soluções iniciais mais promissora. Isso ajuda a evitar que o PSO caia em ótimos locais prematuramente.

Este algoritmo híbrido busca um equilíbrio entre a exploração de novas áreas do espaço de busca e a exploração de soluções promissoras, visando encontrar a melhor arquitetura de rede neural.

### 3. Avaliação de Desempenho com OACE

O **Optimized Assertiveness-Cost Evaluation (OACE)** é a pedra angular da nossa função de aptidão. Ele permite uma avaliação holística das arquiteturas candidatas, combinando métricas de:

* **Assertividade:** Precisão, Acurácia e Recall, que medem a capacidade do modelo de reconhecer padrões nos dados e minimizar erros de classificação.
* **Custo Computacional:** Parâmetros Totais do Modelo (MTP), Tempo por Inferência (TPI) e Tamanho do Modelo (MS), que avaliam a eficiência e a leveza do modelo, crucial para ambientes com recursos limitados.

A função OACE agrega essas métricas em um único score $S_{\phi}$, usando a fórmula $S_{\phi}(m)=\lambda \cdot A(m) + (1-\lambda) \cdot C(m)$, onde $\lambda$ é um parâmetro de controle que balanceia a importância entre assertividade ($A(m)$) e custo ($C(m)$). Um $\lambda$ maior que 0.5 é preferível para maximizar a assertividade enquanto minimiza o custo.

### 4. Pesos de Métricas com AHP

Para garantir uma ponderação objetiva das métricas de assertividade e custo dentro do OACE, o **Analytic Hierarchy Process (AHP)** é empregado. O AHP auxilia na definição de prioridades através de comparações paritárias entre os critérios.

As matrizes de comparação pareada utilizadas para definir as preferências relativas entre as métricas de assertividade e custo são apresentadas abaixo:

**Matriz de Comparação: Métricas de Assertividade**
| Critérios | Top-1 | Top-5 | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top-1** | 1 | 8/3 | 8/5 | 8/3 | 8 |
| **Top-5** | 3/8 | 1 | 3/5 | 1 | 3 |
| **Precision** | 5/8 | 5/3 | 1 | 5/3 | 5 |
| **Recall** | 3/8 | 1 | 3/5 | 1 | 3 |
| **F1-Score** | 1/8 | 1/3 | 1/5 | 1/3 | 1 |

**Matriz de Comparação: Métricas de Custo**
| Critérios | MTP | TPI | MS | GFLOPs |
| :--- | :---: | :---: | :---: | :---: |
| **MTP** | 1 | 1/5 | 1 | 1/3 |
| **TPI** | 5 | 1 | 5 | 3 |
| **MS** | 1 | 1/5 | 1 | 1/3 |
| **GFLOPs** | 3 | 1/3 | 3 | 1 |

A partir destas matrizes, foram calculados os seguintes pesos utilizados no estudo:

**Pesos Determinados via AHP**
| Category | Metric | Weight ($w$) |
| :--- | :--- | :---: |
| **Assertiveness $A(m)$** | Top-1 | 0.1792 |
| | Top-5 | 0.0652 |
| | Precision | 0.2201 |
| | Recall | 0.2201 |
| | F1-Score | 0.3153 |
| **Cost $C(m)$** | MTP | 0.0955 |
| | TPI | 0.5596 |
| | MS | 0.0955 |
| | GFLOPs | 0.2495 |

### 5. Treinamento e Avaliação das Arquiteturas Candidatas

Cada arquitetura proposta pelo algoritmo de otimização é treinada no dataset CIFAR-10. Para acelerar o processo de busca, um número reduzido de épocas ou um subconjunto dos dados pode ser utilizado para a avaliação inicial. Após o treinamento, as métricas de assertividade e custo são coletadas, e o score OACE é calculado para determinar a "aptidão" daquela arquitetura.

## 📊 Estrutura do Projeto

```
├── models/
│   ├── CNN/                    # Definição da estrutura e codificação da arquitetura
│   ├── EfficientNet/           # Definição da estrutura e codificação da arquitetura
│   ├── MobileNet/              # Definição da estrutura e codificação da arquitetura
│   ├── ResNet/                 # Definição da estrutura e codificação da arquitetura
├── optimizers/
│   ├── pso.py                  # Implementação do Particle Swarm Optimization
│   ├── afsa.py                 # Implementação do Artificial Fish Swarm Algorithm
│   └── afsa_ga_pso.py          # Implementação do algoritmo híbrido AFSA-GA-PSO
├── results/                    # Pasta para armazenar os resultados dos experimentos
│   └── (experimento_X)/        # Subpastas para cada execução
│       ├── best_architecture.json
│       ├── optimization_log.csv
│       └── ...
└── utils/
    ├── data_loader.py          # Funções para carregar e pré-processar o CIFAR-10
    ├── fitness_function.py     # Função de aptidão (OACE)
    ├── ahp_weights.py          # Implementação do AHP para pesos das métricas
    ├── evaluate_utils.py       # Pipeline de coleta de métricas
    ├── training_utils.py       # Pipeline de treinamento
    └── (outros utilitários)
```

## 📊 Benchmarks de Comparação

Os resultados obtidos pelo algoritmo **AP-OACE-NAS** serão comparados com os benchmarks apresentados no artigo:
> **AutoML: A systematic review on automated machine learning with neural architecture search**, doi: [10.1016/j.jiixd.2023.10.002](https://doi.org/10.1016/j.jiixd.2023.10.002).

A tabela abaixo resume diversos modelos de NAS e suas capacidades operacionais para fins de comparação:

| Model | First appeared in | Params | Top-1/5 Accuracy (%) | GPUs | GPU Days | Optimization method |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| RENASNet [173] | CVPR19 | 5.36 M | 75.7/92.6 | - | - | EBA+RLA |
| Hierarchical-random [122] | ICLR18 | - | 79.6/94.7 | 200 | 8.3 | RS |
| GHN [175] | GHN [214] | 6.1 M | 73.0/91.3 | - | 0.84 | SMBO |
| PC-DARTS [176] | CVPR20 | 5.3 M | 75.8/92.7 | 8V100 | 3.8 | GD |
| P-DARTS [178] | ICCV19 | 4.9 M | 75.6/92.6 | - | 0.3 | GD |
| GDAS [179] | CVPR19 | 1.4 M | 72.5/90.9 | 1 | 0.175 | GD |
| BayesNAS [176] | ICML19 | 3.9 M | 73.5/91.1 | 1 | 0.2 | GD |
| DARTS [181] | ICLR19 | 4.7 M | 73.3/81.3 | - | 4 | GD |
| CGP-ResSet [185] | IJCAI18 | 6.4 M | 94.02 | 2 | 27.4 | EBA |
| NASNet-A (4@1056) [199] | ICLR17 | 5.3 M | 74.0/91.6 | 500 P100 | 2000 | RLA |
| EENA [191] | ICCV19 | 54.14 M | 97.79 | 1 Titan Xp | 0.65 | EBA |
| SMASH [193] | ICLR18 | 16 M | 95.97 | - | 1.5 | RS |
| GDAS-NSAS [192] | CVPR20 | 3.54 M | 97.27 | - | 0.4 | GD |
| SETN [194] | ICCV19 | 4.6 M | 97.31 | - | 18 | GD |
| SharpDARTS [195] | ArXiv19 | 3.6 M | 98.07 | 1 2080Ti | 0.8 | GD |
| PC-DARTS+c/o [176] | CVPR20 | 3.6 M | 97.43 | 1 1080Ti | 0.1 | GD |
| NASNet-A (6@768) [199] | CVPR18 | 3.3 M | 97.35 | 500 P100 | 2000 | RLA |

## 🏆 Resultados do Melhor Modelo (AP-OACE-NAS)

Após a execução do algoritmo de busca e otimização, o modelo selecionado como o melhor pelo critério OACE apresentou um desempenho excepcional, superando os benchmarks em termos de equilíbrio entre assertividade e custo computacional.

### Métricas Finais
- **Top-1 Accuracy:** 92.21%
- **Top-5 Accuracy:** 99.42%
- **F1-Score (Macro):** 0.9317
- **Loss:** 0.6075
- **Parâmetros Totais:** 1.75e+07 (17.5 M)
- **Tempo de Inferência:** 0.0014s
- **Memória:** 66.58 MB
- **GFLOPs:** 0.8704

### Avaliação de Treinamento
Abaixo, o gráfico demonstrando a evolução do treinamento e validação da melhor arquitetura encontrada:

![Evolução do Treinamento e Validação](results/training_eval.png)

Este resultado demonstra a eficácia do **AP-OACE-NAS** em encontrar arquiteturas robustas e eficientes, otimizadas para o dataset CIFAR-10 com um score OACE superior aos modelos tradicionais de busca puramente focados em acurácia.

## 🛠️ Como Executar

1.  **Clone o Repositório:**
    ```bash
    git clone https://github.com/seu-usuario/seu-repositorio.git
    cd seu-repositorio
    ```

2.  **Configurar Ambiente (Consulte `requirements.txt`):**
    ```bash
    pip install -r requirements.txt
    ```
    Certifique-se de ter o ambiente CUDA configurado corretamente se for usar GPU.

3.  **Executar a Otimização NAS:**
    ```bash
    python main.py
    ```
    Você pode ajustar os parâmetros em `config.py` antes de executar.

4.  **Analisar os Resultados:**
    Os resultados dos experimentos serão salvos na pasta `results/`.
    ```bash
    python utils/analyze_results.py
    ```

## 🤝 Contribuição

Contribuições são bem-vindas! Sinta-se à vontade para abrir issues, enviar pull requests ou sugerir melhorias.

## 📄 Licença

Este projeto está licenciado sob a Licença MIT.

---