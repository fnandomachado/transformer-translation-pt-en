# Análise de Implementação do Transformer para Tradução Neural

### 1\. Objetivo do Projeto

O objetivo deste projeto é a implementação e análise de um modelo Transformer para a tarefa de tradução automática do português para o inglês. Baseado no tutorial oficial do TensorFlow, o trabalho busca aplicar os conceitos teóricos da arquitetura em um experimento prático, avaliando seus resultados, desafios computacionais e trade-offs de implementação.

### 2\. Dataset Utilizado

O modelo foi treinado com o dataset **`ted_hrlr_translate/pt_to_en`** do TensorFlow Datasets. Foi utilizado o conjunto de dados de treinamento completo, que consiste em aproximadamente 52.000 pares de sentenças extraídas de transcrições de palestras do TED.

### 3\. Como Rodar o Projeto

#### 3.1. Dependências

As principais bibliotecas necessárias para a execução do projeto são:

  * `tensorflow`
  * `tensorflow-text`
  * `tensorflow-datasets`
  * `numpy`

Elas podem ser instaladas com o seguinte comando:

```bash
pip install tensorflow tensorflow-text tensorflow-datasets numpy
```

#### 3.2. Comandos de Execução

1.  **Clone o repositório:**
    ```bash
    git clone <URL_DO_SEU_REPOSITORIO>
    cd <NOME_DO_SEU_REPOSITORIO>
    ```
2.  **Execute o script:**
    ```bash
    python transformer-translation.py
    ```

#### 3.3. Treinamento em CPU vs. GPU

O script utiliza o TensorFlow, que detecta e prioriza automaticamente uma GPU, se disponível e corretamente configurada (drivers NVIDIA e CUDA). Para forçar a execução em CPU ou comparar o desempenho, a maneira mais prática é alterar o ambiente de execução (por exemplo, no Google Colab, em `Ambiente de execução` \> `Alterar o tipo de ambiente de execução`).

### 4\. Resultados do Experimento (Linha de Base em CPU)

O treinamento foi conduzido por 5 épocas em um ambiente sem aceleração por GPU de alta performance. Os resultados a seguir servem como uma linha de base para o desempenho do modelo neste cenário. Uma comparação direta com GPU é um dos próximos passos recomendados.

**Tabela de Métricas por Época**
| Época | Loss (Treino) | Accuracy (Treino) | Val\_Loss | Val\_Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 7.9529 | 0.0549 | 5.2274 | 0.2326 |
| 2 | 4.8944 | 0.2626 | 4.1474 | 0.3459 |
| 3 | 3.9534 | 0.3682 | 3.5182 | 0.4223 |
| 4 | 3.3206 | 0.4356 | 3.2067 | 0.4547 |
| 5 | 2.9038 | 0.4804 | **2.9561** | **0.4869** |

  * **Tempo Total de Treinamento:** **145.65 minutos** (\~2.4 horas).
  * **Loss Final (Validação):** 2.9561.
  * **Acurácia Final (Validação):** 48.69%.

### 5\. Análise Gráfica (Resultados Visuais)

**(Nesta seção, seriam inseridos os prints dos gráficos gerados)**

  * **Gráfico de Perda/Época:** Com base nos resultados da tabela, o gráfico de perda (`loss`) mostraria uma queda acentuada e consistente tanto para os dados de treino quanto para os de validação. A curva de validação acompanharia a de treino, indicando que o modelo generalizou bem durante as 5 épocas, sem sinais de overfitting severo.

  * **Gráfico de Atenção:** A visualização dos mapas de atenção é crucial para interpretar o comportamento do modelo. Os prints mostrariam como, ao gerar uma palavra em inglês, o modelo atribui pesos (atenção) a palavras específicas na sentença original em português, revelando o alinhamento que ele aprendeu.

### 6\. Percepções Pessoais

  * **O que foi fácil:** A API Keras e a modularidade do TensorFlow simplificaram a construção da arquitetura. Definir componentes complexos como camadas de atenção e blocos de encoder/decoder de forma isolada tornou o processo gerenciável.

  * **O que foi difícil:** O desafio principal foi a depuração de erros relacionados a dimensões de tensores e o correto gerenciamento do **mascaramento**. Os avisos (`UserWarning`) sobre a propagação da máscara exigiram uma análise cuidadosa para confirmar que a função de perda customizada (`masked_loss`) garantia a integridade do treinamento.

  * **Trade-offs:** O principal trade-off foi entre **tempo de execução e complexidade do modelo**. Foi utilizada uma arquitetura simplificada, mas mesmo assim o treinamento demandou quase 2.5 horas. Isso demonstra que modelos Transformer exigem um balanço cuidadoso entre a capacidade do modelo e os recursos computacionais disponíveis.

  * **Gargalos:** O gargalo absoluto foi o **desempenho da CPU**. O tempo médio de \~29 minutos por época tornou a experimentação lenta. As operações de *self-attention*, com sua complexidade quadrática, são a causa principal dessa lentidão em hardware não especializado.

### 7\. Próximos Passos

Para evoluir este projeto, os seguintes passos são recomendados:

  * **Treinamento em GPU:** Realizar o mesmo treinamento em uma GPU para obter uma comparação direta de desempenho (tempo/época, tempo total) e validar a aceleração massiva esperada.
  * **Avaliar Tokenizadores Melhores:** Utilizar bibliotecas como **KerasNLP** ou treinar um tokenizador customizado (ex: SentencePiece) para melhorar a representação do vocabulário e lidar melhor com palavras raras.
  * **Utilizar Mixed Precision:** Implementar o treinamento com precisão mista (`tf.keras.mixed_precision`) no ambiente GPU para acelerar ainda mais os cálculos e reduzir o consumo de memória.
  * **Ajustar Hiperparâmetros:** Com um treinamento mais rápido, explorar uma arquitetura mais profunda (ex: `num_layers=4`, `d_model=128`) e treinar por mais épocas para buscar uma `loss` menor e uma acurácia maior.
  * **Implementar Beam Search:** Substituir a decodificação atual por *beam search* para melhorar a qualidade e a fluidez das traduções geradas na inferência.
