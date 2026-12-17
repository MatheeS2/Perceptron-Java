# Documentação do processo de desenvolvimento

**Trabalho prático — Classificação de imagens com MLP**
Disciplina: Inteligência Artificial / Aprendizado Supervisionado

---

## 1. Ponto de partida

Recebi três materiais: o enunciado, uma base com dez pastas de animais
(`DataBase/`) e um esqueleto em Java (`MLP.java`) que já trazia a rede
funcionando — propagação direta, retropropagação, matriz de confusão, relatório
em PNG, salvamento do modelo e um comando `predict`.

Antes de programar, montei uma lista comparando o que o enunciado exigia com o
que o esqueleto já entregava. Levou uns quarenta minutos e deixou claro que não
era um projeto "do zero", e sim de **complementação**. O que faltava:

- divisão em **três** conjuntos (o código fazia só 80/20 treino/teste);
- **validação por época** e curvas de aprendizagem;
- pelo menos **três configurações** comparadas de forma justa;
- **especificidade** e matriz de confusão **normalizada**;
- **demonstração visual** com imagem, classe real, classe prevista e confiança;
- registro de tempo, semente e condições de execução.

## 2. Decisões tomadas antes de escrever código

**Manter Java puro.** Era tentador migrar para Python com scikit-learn, mas o
esqueleto já implementava a retropropagação à mão, e é exatamente isso que o
trabalho quer demonstrar.

**Limitar a 1.400 imagens por classe.** A base é desbalanceada (de 1.439 a 4.856
imagens por classe). Cortar todas no tamanho da menor resolve o desbalanceamento
na origem e torna a acurácia uma medida interpretável.

**Mudar um fator por vez.** Em vez de buscar a melhor configuração às cegas,
organizei o trabalho como uma sequência de versões (V0 a V6), cada uma alterando
um único fator, todas sobre a mesma divisão dos dados. O programa classifica cada
versão como *aprovada* ou *descartada* comparando o F1 macro de validação com o
melhor resultado obtido até ali.

## 3. Dificuldades (e o que aprendi com cada uma)

**A melhoria "certa" que quase não apareceu.** Troquei sigmoide + erro quadrático
por **softmax + entropia cruzada** com minilotes e momento, esperando um salto.
O F1 subiu de 34,34% para 35,19% — menos de um ponto. A troca está certa (o
gradiente da saída vira simplesmente `p − y`, sem derivada de ativação para
estrangular o sinal), mas o ganho real foi outro: **o tempo por época caiu de
33,6 s para 16,7 s**, porque minilotes podem ser distribuídos entre as threads.
Foi isso que viabilizou testar tudo o que veio depois.

**O bug mais chato de todos.** Ao paralelizar, os resultados mudavam a cada
execução. Os vetores `a`, `z` e `delta` eram **campos da classe**: todas as
threads escreviam nos mesmos arrays. Criei a classe interna `Ctx`, uma área de
trabalho por thread, e passei a somar os gradientes sempre na mesma ordem
(contexto 0, 1, 2, …) — soma de ponto flutuante não é associativa. Isso resolveu
a corrida **e** devolveu a reprodutibilidade.

**Quase cometi vazamento de dados.** Minha primeira padronização z-score
calculava média e desvio sobre a base inteira, usando informação do teste. Movi o
cálculo para depois da divisão e usando **somente o treino**. O mesmo vale para o
espelhamento: aumentar antes de dividir colocaria a mesma foto nos dois lados.

**Taxa alta demais mata o treino na hora.** Com taxa 0,08 (versão V2) a perda
travou em 2,3081 — o logaritmo de 10, exatamente a perda de quem distribui
probabilidade igual entre dez classes — e a acurácia ficou em 10%. As unidades
ReLU morreram em bloco no primeiro passo.

**Dropout demais mata o treino em silêncio.** Diante da diferença entre treino e
validação, configurei dropout de 60% (versão V4) achando que mais regularização
seria melhor. O F1 caiu de 36,18% para **7,84%** e a acurácia de treino não
passou de 16%: a rede deixou de conseguir ajustar até os dados que via. Trocar o
valor para 30% regularizou sem sufocar.

**O gargalo não era a rede.** Depois de esgotar os ajustes de arquitetura, taxa e
regularização, eu estava empacado em 36%. A pergunta que destravou o projeto foi
*o que exatamente estou entregando para a rede?* — 3.072 números que são pixels
em ordem de leitura, sem nenhuma noção de vizinhança. Implementei **HOG
(histogramas de gradientes orientados) + descritores de cor**: a mesma MLP, a
mesma retropropagação, outra entrada. O F1 foi de 36,18% para **49,54%**, e já na
primeira época a validação bateu 44%.

**Um bug que só o HOG revelou.** Meu aumento de dados invertia o *vetor*, trocando
a coluna *i* pela coluna *largura − 1 − i*. Correto enquanto o vetor fosse uma
imagem — com HOG ele é uma sequência de histogramas, e invertê-la produz ruído.
Passei a espelhar na imagem, antes de extrair as características.

**Expectativa × realidade.** O resultado final é **50,76% de acurácia** no
conjunto de teste, cinco vezes o acaso. Não é alto em termos absolutos, e o
relatório discute por quê: a diferença de 42 pontos para o treino mostra que uma
MLP densa sobre descritores de 64×64 tem teto. A versão V5 chegou a **99,85% de
acurácia no treino** com 48,52% na validação — a demonstração mais limpa de
memorização que os experimentos produziram.

## 4. Pequenas vitórias

- A **matriz de confusão normalizada** deixou óbvio quais classes se confundem
  (cachorro ↔ gato, 35 casos em cada direção), algo que as contagens absolutas
  escondiam.
- A folha `predicoes_teste.png` explica os erros sozinha: vários são fotos com
  fundo dominante ou animal pequeno no quadro.
- A **parada antecipada com restauração** dos pesos da melhor época de validação
  é barata de implementar e melhorou quase todas as versões.
- O **veredito automático** (*aprovada* / *descartada*) tirou de mim a tentação de
  contar a história a favor das ideias de que eu gostava mais.
- O comando `avaliar`, que aplica o modelo salvo a uma pasta mantida à parte
  (`DataPrediction/`) e calcula as métricas completas: 47,14% ali contra 50,76%
  no teste reservado — um segundo teste, independente da divisão interna.
- O comando `stats`, escrito só para preencher a seção da base, revelou uma
  imagem de 6016×6000 pixels na pasta `Gato`.

## 5. Linha do tempo aproximada

| Etapa | Tempo |
|-------|-------|
| Leitura do enunciado e inventário do que faltava | ~40 min |
| Softmax, entropia cruzada e divisão 70/15/15 | ~2 h |
| Minilotes, momento e paralelização (incluindo a caça ao bug de concorrência) | ~3 h |
| Métricas adicionais, curvas e relatórios gráficos | ~2 h 30 |
| Dropout e extração de características HOG + cor | ~3 h |
| Execução das sete versões e coleta de evidências | 55 min de máquina |
| Redação do relatório e desta documentação | ~3 h |

## 6. Ferramentas utilizadas

Microsoft OpenJDK 21 (LTS); Visual Studio Code com o *Extension Pack for Java*
(execução por F5 e tarefas de compilação); Windows PowerShell; Microsoft Edge em
modo *headless* para gerar os PDFs. Nenhuma biblioteca de aprendizado de máquina
foi usada: todos os gráficos e relatórios em PNG são desenhados com
`java.awt.Graphics2D` e gravados com `javax.imageio`.

## 7. O que eu faria diferente

Teria questionado a **representação de entrada** na primeira semana. Gastei a
maior parte do projeto ajustando camadas, taxas e regularizadores enquanto o
gargalo estava no que a rede recebia: a pergunta "o que ela está vendo?" deveria
ter vindo antes de "quantos neurônios ela tem?". Teria também escrito um teste
que extrai as características de uma imagem e da sua versão espelhada e compara —
o bug do espelhamento teria aparecido em dois minutos.
