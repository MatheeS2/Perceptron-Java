# Classificação de imagens com MLP (Java puro)

> ### ⚠ Esta cópia não inclui as imagens
> As pastas `DataBase/` (564 MB) e `DataPrediction/` (22 MB) foram removidas para
> que o pacote caiba em ~14 MB. Código, documentação, PDFs, modelo treinado e
> todas as evidências de execução estão aqui.
> **Para repor a base, veja [ESTRUTURA_DA_BASE.md](ESTRUTURA_DA_BASE.md).**

Trabalho prático de Inteligência Artificial / Aprendizado Supervisionado.
Rede neural **Multilayer Perceptron** implementada do zero em Java 21, sem
bibliotecas externas de aprendizado de máquina: apenas a biblioteca padrão
(`java.awt`, `javax.imageio`, `java.nio`, `java.util.concurrent`).

> **Não** utiliza rede convolucional nem modelo pré-treinado, conforme a
> restrição do enunciado.

**Resultado da versão entregue (V6):** 50,76% de acurácia e 51,02% de F1 macro
em um conjunto de teste de 2.100 imagens aberto uma única vez, e 47,14% em uma
pasta externa de 70 imagens que nunca participou de nenhuma etapa. Com dez
classes equilibradas, o acaso vale 10%.

---

## 1. Estrutura de pastas

```
Trabalho perceptron/
├── src/
│   ├── MLP.java              # todo o código-fonte (rede, métricas, relatórios, CLI)
│   └── Comandos              # comandos originais de referência
├── bin/                      # .class gerados pela compilação
├── DataBase/                 # base de treinamento, uma subpasta por classe
│   ├── Aranha/  Boi/  Borboleta/  Cachorro/  Carneiro/
│   └── Cavalo/  Elefante/  Esquilo/  Galinha/  Gato/
├── DataPrediction/           # imagens avulsas para demonstração de predição
├── resultados/               # TODOS os artefatos gerados pela execução
├── docs/
│   ├── estilo.css                    # folha de estilo compartilhada dos documentos
│   ├── Relatorio_MLP.html/.pdf       # relatório técnico (entrega principal)
│   ├── Experiencia_do_Projeto.html/.pdf  # experiência, dificuldades e sucessos
│   └── Processo_Desenvolvimento.md   # documentação curta do processo
└── .vscode/                          # tarefas de compilação e execução
```

> Os dois arquivos `.html` dependem de `estilo.css`, que precisa ficar na mesma
> pasta. Para enviar um documento isolado, use o `.pdf`, que já é autocontido.

Para regerar os PDFs a partir dos HTML (a folha de estilo já traz as regras de
impressão). O `--user-data-dir` é necessário: sem ele, um Edge já aberto
intercepta o comando e o PDF não é gerado.

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --disable-gpu --no-first-run "--user-data-dir=$env:TEMP\mlp-edge-profile" --no-pdf-header-footer "--print-to-pdf=$PWD\docs\Relatorio_MLP.pdf" "$PWD\docs\Relatorio_MLP.html"
```

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --disable-gpu --no-first-run "--user-data-dir=$env:TEMP\mlp-edge-profile" --no-pdf-header-footer "--print-to-pdf=$PWD\docs\Experiencia_do_Projeto.pdf" "$PWD\docs\Experiencia_do_Projeto.html"
```

No VS Code, as mesmas ações estão nas tarefas **7** e **8**.

A base precisa apenas obedecer à convenção **uma subpasta por classe**. O nome
da pasta vira o nome da classe e o índice do neurônio de saída é definido pela
ordem alfabética das pastas.

---

## 2. Pré-requisitos

| Item | Versão usada | Observação |
|------|--------------|------------|
| JDK  | Microsoft OpenJDK 21.0.13 (LTS) | Mínimo: Java 17 (`record`, `switch` com seta, text blocks) |
| SO   | Windows 11 Pro 26300 | Código independente de SO |
| CPU  | AMD Ryzen 5 4600G (6 núcleos / 12 threads) | O treinamento usa todos os núcleos |
| RAM  | 16 GB | Recomenda-se `-Xmx8g` para a base completa |

Verificação rápida:

```powershell
javac -version
java -version
```

---

## 3. Compilação

```powershell
javac -encoding UTF-8 -d bin src\MLP.java
```

---

## 3.1 Executar direto do VS Code (recomendado)

O projeto já vem configurado em `.vscode/`. Abra **a pasta do projeto**
(`Arquivo → Abrir Pasta…`), não um arquivo solto.

**Na primeira vez:** o VS Code sugere instalar o *Extension Pack for Java*
(aceite, se aparecer) e leva cerca de um minuto preparando o projeto — aguarde
a barra de status parar de girar antes de executar.

### Botão de executar (F5)

Abra o painel **Executar e Depurar** (`Ctrl+Shift+D`), escolha uma configuração
na lista e pressione **F5**:

| Configuração | O que faz | Tempo |
|---|---|---|
| 1 · Estatísticas da base | contagem, formatos e resoluções por classe | ~20 s |
| 2 · Demonstração rápida | avalia a pasta `DataPrediction/` com o modelo já treinado | ~20 s |
| 3 · Prever uma imagem | pede o caminho e classifica | instantâneo |
| 4 · Teste de fumaça | treina 3 épocas, só para conferir que tudo roda | ~2 min |
| 5 · Experimentos completos | as 7 versões do relatório, da V0 à V6 | ~70 min |
| 6 · Experimentos com janela gráfica | o mesmo, abrindo a interface Swing ao final | ~70 min |
| 7 · Demonstração do teste | gera `predicoes_teste.png` a partir do modelo salvo | ~1 min |

A compilação acontece sozinha antes de cada execução, e o diretório de trabalho
é sempre a raiz do projeto — por isso `DataBase/`, `DataPrediction/` e
`resultados/` são encontrados sem precisar de caminho absoluto.

> Para a apresentação, use a configuração **2**: ela roda em segundos e mostra
> métricas reais sem precisar retreinar.

### Tarefas (`Ctrl+Shift+B`)

Funcionam **sem nenhuma extensão instalada**, usando o `javac`/`java` do PATH:

- `Ctrl+Shift+B` → compila (`1 · Compilar`), com os erros aparecendo no painel *Problemas*;
- `Ctrl+Shift+P` → *Tarefas: Executar tarefa* → lista as demais, incluindo
  **7 · Gerar o PDF do relatório**, que reconstrói `docs/Relatorio_MLP.pdf` a
  partir do HTML.

> Se aparecer `javac não é reconhecido`, o VS Code foi aberto antes da
> instalação do JDK: feche e abra de novo para ele herdar o `PATH` atualizado.

---

## 4. Execução pela linha de comando

Todos os comandos devem ser executados a partir da **raiz do projeto** (a pasta
que contém `DataBase/`). Os artefatos são sempre gravados em `resultados/`.

### 4.1 Estatísticas da base (não treina nada)

```powershell
java -Xmx8g -cp bin MLP stats DataBase
```

Imprime, por classe, a quantidade de imagens e as resoluções mínima, mediana e
máxima; grava `resultados/base_estatisticas.csv`.

### 4.2 Experimentos (fluxo principal do trabalho)

```powershell
java -Xmx8g -cp bin MLP experiments DataBase --epocas 20
```

Executa, em sequência, as **sete versões** definidas em `MLP.configuracoes(...)`
sobre **exatamente a mesma divisão** de treino/validação/teste, escolhe a melhor
pelo F1-score macro de validação e só então avalia o conjunto de teste.

Cada versão muda **um** fator em relação à anterior, de modo que a tabela
comparativa funciona como o histórico de evolução do projeto:

| Versão | O que muda | Representação |
|---|---|---|
| `V0-sigmoide-erro-quadratico` | ponto de partida: sigmoide + erro quadrático, lote 1 | pixels 32×32 |
| `V1-softmax-minilote` | softmax + entropia cruzada, minilotes de 32, momento | pixels 32×32 |
| `V2-taxa-alta` | taxa de aprendizagem 8× maior | pixels 32×32 |
| `V3-L2-aumento` | regularização L2 + espelhamento horizontal | pixels 32×32 |
| `V4-dropout-alto` | dropout de 60% | pixels 32×32 |
| `V5-hog-cor` | troca a entrada por HOG + descritores de cor | HOG 64×64 |
| `V6-hog-cor-aumento` | HOG + cor, dropout 30%, L2 e espelhamento | HOG 64×64 |

O programa classifica cada versão como **aprovada** ou **descartada** comparando
o F1 macro de validação com o melhor resultado obtido até ali — o critério é do
código, não da redação do relatório.

Acrescente `--gui` para abrir a janela Swing com arquitetura, curvas e relatórios.

### 4.3 Treinar uma única configuração

```powershell
java -Xmx8g -cp bin MLP train DataBase resultados\modelo.mlp --epocas 30
```

### 4.4 Analisar uma pasta separada de imagens

Este é o comando para avaliar um conjunto de imagens **que não participou do
treinamento**, mantido em pasta própria (por exemplo `DataPrediction/`):

```powershell
java -Xmx8g -cp bin MLP avaliar resultados\modelo.mlp DataPrediction
```

Como funciona:

- Se a pasta tiver **subpastas com os mesmos nomes das classes do modelo**
  (`DataPrediction/Gato/`, `DataPrediction/Elefante/`, …), essas subpastas são
  lidas como rótulos verdadeiros e o comando calcula **todas as métricas**:
  matriz de confusão absoluta e normalizada, precisão, revocação, F1,
  especificidade, acurácia e acurácia balanceada.
- Imagens soltas na raiz da pasta, ou em subpastas que o modelo não conhece,
  são apenas classificadas e listadas à parte, com as três classes mais prováveis.
- Gera `resultados/metricas_<pasta>.png`, `predicoes_<pasta>.png`,
  `predicoes_<pasta>.csv` (uma linha por imagem) e `metricas_<pasta>.csv`.

### 4.5 Predição de imagens avulsas (sem retreinar)

```powershell
java -cp bin MLP predict resultados\modelo.mlp DataPrediction\Gato\1.jpg
```

Aceita também uma pasta inteira (varre as subpastas):

```powershell
java -cp bin MLP predict resultados\modelo.mlp DataPrediction\Elefante
```

### 4.5 Demonstração a partir de um modelo salvo

```powershell
java -Xmx8g -cp bin MLP demo resultados\modelo.mlp DataBase --n 8
```

Reconstrói a mesma divisão (mesma semente), reavalia o conjunto de teste e gera
`resultados/predicoes_teste.png` com acertos e erros lado a lado.

---

## 5. Como as imagens viram vetores

O código suporta **duas representações** de entrada, selecionadas por versão no
campo `entrada` de cada `Config`. A rede é a mesma nos dois casos; o que muda é
o que ela recebe.

**`PIXELS` — 3.072 componentes.** A imagem é reduzida a 32×32 e os canais R, G e
B de cada pixel viram números em `[0,1]`, em ordem de leitura. É a representação
do código original. Simples, mas o vetor não carrega nenhuma noção de
vizinhança: deslocar o animal alguns pixels muda o vetor inteiro.

**`HOG` — 2.004 componentes.** A imagem é reduzida a 64×64 e descrita por:

1. **HOG** (1.764 componentes) — o gradiente de cada pixel é calculado por
   diferenças centrais; a magnitude é acumulada em 9 faixas de orientação por
   célula de 8×8; os histogramas são normalizados em blocos de 2×2 células com
   passo 1, o que dá robustez a iluminação e contraste;
2. **cor por região** (192) — a média de R, G e B em cada célula de uma grade 8×8;
3. **cor global** (48) — um histograma de 16 faixas por canal.

> HOG **não** é uma camada convolucional nem um modelo pré-treinado: é um cálculo
> determinístico, implementado à mão em `MLP.hogCorDe(...)`, que não usa nenhuma
> informação externa à imagem. A classificação continua inteiramente a cargo da
> MLP treinada por retropropagação.

---

## 6. Artefatos gerados em `resultados/`

| Arquivo | Conteúdo |
|---------|----------|
| `base_estatisticas.csv` | contagem, formatos e resoluções por classe |
| `log_experimentos.txt` | log completo da execução (evidência bruta) |
| `historico_<config>.csv` | perda e acurácia época a época |
| `curva_<config>.png` | curva de aprendizagem (perda treino, perda validação, acurácia validação) |
| `metricas_validacao_<config>.png/.csv` | métricas de validação por configuração |
| `matriz_confusao_<conjunto>.csv` | matriz absoluta e normalizada por classe real |
| `comparativo_experimentos.png/.csv` | tabela comparativa das sete versões, com o veredito |
| `evolucao_experimentos.png` | gráfico da evolução: uma barra por versão, aprovadas em verde |
| `metricas_treino_melhor.png` / `metricas_teste_melhor.png` | avaliação final do modelo escolhido |
| `predicoes_teste.png` | demonstração com imagem, classe real, classe prevista e confiança |
| `modelo.mlp` | pesos, biases, classes e parâmetros de pré-processamento |

---

## 7. Reprodutibilidade

Os parâmetros que controlam a reprodução estão no bloco de constantes no topo de
`src/MLP.java`:

```java
static final int     LARGURA = 32, ALTURA = 32;   // representação de pixels
static final boolean RGB = true;
static final long    SEMENTE = 42;
static final int     MAX_POR_CLASSE = 1400;
static final double  P_TREINO = 0.70, P_VALIDACAO = 0.15;

static final int HOG_LADO = 64, HOG_CELULA = 8;   // representação HOG + cor
static final int HOG_BINS = 9,  HOG_BLOCO  = 2;
static final int COR_GRADE = 8, COR_BINS   = 16;
```

A semente também controla o sorteio do **dropout**: cada thread tem o seu próprio
gerador, semeado a partir da semente global mais o índice da thread, e a divisão
do lote entre as threads é fixa — então o sorteio é aleatório e, ao mesmo tempo,
idêntico a cada execução.

A mesma semente controla: o sorteio das imagens de cada classe, a divisão
estratificada, a inicialização dos pesos e o embaralhamento de cada época.
A soma dos gradientes paralelos é feita sempre na mesma ordem (contexto 0, 1,
2, …), de modo que o resultado **não depende** do escalonamento das threads.

Executando duas vezes o mesmo comando na mesma máquina, as métricas são idênticas.

---

## 8. Licença e origem da base

A base `DataBase/` foi fornecida junto ao enunciado da disciplina e está
organizada em dez pastas de classes de animais. Os nomes dos arquivos indicam
duas origens combinadas: parte segue o padrão do conjunto público
**Animals-10** (Kaggle, Alessio Corrado, licença CC BY-SA 4.0 — imagens
coletadas do Google Images) e parte segue padrões de coleta por buscador
(`OIP-*.jpeg`) ou numeração sequencial. Por não haver arquivo de licença
distribuído com a base, ela é utilizada aqui **exclusivamente para fins
acadêmicos**, sem redistribuição.

`DataPrediction/` contém sete imagens por classe, separadas da base de
treinamento, usadas apenas para demonstrar o comando `predict`.

---

## 9. Referências

- HAYKIN, S. *Redes Neurais: Princípios e Prática*. 2. ed. Porto Alegre: Bookman, 2001.
- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. *Deep Learning*. MIT Press, 2016. Cap. 6 (Deep Feedforward Networks) e 8 (Optimization).
- RUMELHART, D.; HINTON, G.; WILLIAMS, R. *Learning representations by back-propagating errors*. Nature, v. 323, p. 533–536, 1986.
- GLOROT, X.; BENGIO, Y. *Understanding the difficulty of training deep feedforward neural networks*. AISTATS, 2010.
- HE, K. et al. *Delving Deep into Rectifiers*. ICCV, 2015.
- DALAL, N.; TRIGGS, B. *Histograms of Oriented Gradients for Human Detection*. CVPR, 2005. (base da representação HOG usada aqui)
- SRIVASTAVA, N. et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR, v. 15, 2014.
- POLYAK, B. T. *Some methods of speeding up the convergence of iteration methods*. USSR Comp. Math., 1964. (momento)
- SOKOLOVA, M.; LAPALME, G. *A systematic analysis of performance measures for classification tasks*. Information Processing & Management, v. 45, n. 4, 2009.
- Documentação oficial do Java SE 21 — `javax.imageio`, `java.awt.image`, `java.util.concurrent`.
