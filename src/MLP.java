import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.GraphicsEnvironment;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.IntStream;
import java.util.stream.Stream;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.ImageInputStream;
import javax.swing.ImageIcon;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTabbedPane;
import javax.swing.SwingUtilities;

/**
 * Rede neural Perceptron Multicamadas (MLP) totalmente conectada.
 *
 * <p>Implementa treinamento supervisionado por backpropagation com descida do
 * gradiente em minilotes (mini-batch SGD), momento, regularizacao L2, decaimento
 * da taxa de aprendizagem, saida softmax com entropia cruzada, separacao
 * estratificada em treino/validacao/teste, metricas multiclasse completas e
 * exportacao de relatorios graficos. Nao utiliza nenhuma biblioteca externa:
 * apenas a biblioteca padrao do Java (java.awt / javax.imageio / java.nio).
 *
 * <p>Comandos disponiveis (ver README.md):
 * <pre>
 *   java MLP stats       &lt;dataset&gt;
 *   java MLP train       &lt;dataset&gt; [modelo.mlp] [flags]
 *   java MLP experiments &lt;dataset&gt; [flags]
 *   java MLP predict     &lt;modelo.mlp&gt; &lt;imagem...&gt;
 *   java MLP demo        &lt;modelo.mlp&gt; &lt;dataset&gt; [n]
 * </pre>
 */
public class MLP {

    // =====================================================================
    // 1. CONFIGURACAO GLOBAL DO EXPERIMENTO (alterar somente aqui)
    // =====================================================================

    /** Largura em pixels para a qual toda imagem e redimensionada. */
    static final int LARGURA = 32;
    /** Altura em pixels para a qual toda imagem e redimensionada. */
    static final int ALTURA = 32;
    /** true = tres canais RGB; false = um canal em escala de cinza. */
    static final boolean RGB = true;
    /** Semente unica: controla sorteio do subconjunto, divisao, pesos e embaralhamento. */
    static final long SEMENTE = 42;
    /** Maximo de imagens usadas por classe (equilibra a base e limita o custo). */
    static final int MAX_POR_CLASSE = 1400;
    /** Proporcao do conjunto de treinamento. */
    static final double P_TREINO = 0.70;
    /** Proporcao do conjunto de validacao (o restante vai para teste). */
    static final double P_VALIDACAO = 0.15;
    /** Pasta onde todos os artefatos de execucao sao gravados. */
    static final Path SAIDA = Path.of("resultados");
    /** Numero de threads usadas no treinamento e na inferencia. */
    static final int THREADS = Math.max(1, Runtime.getRuntime().availableProcessors());

    // ---- Parametros da representacao HOG + cor (ver secao 2.1) ----
    /** Lado da imagem usada na extracao de caracteristicas. */
    static final int HOG_LADO = 64;
    /** Lado de cada celula, em pixels. */
    static final int HOG_CELULA = 8;
    /** Numero de faixas de orientacao em [0, 180). */
    static final int HOG_BINS = 9;
    /** Lado do bloco de normalizacao, em celulas. */
    static final int HOG_BLOCO = 2;
    /** Lado da grade usada nas medias de cor por regiao. */
    static final int COR_GRADE = 8;
    /** Numero de faixas do histograma global de cor, por canal. */
    static final int COR_BINS = 16;

    /**
     * Representacao de entrada da rede.
     *
     * <p>PIXELS entrega os pixels normalizados, como no codigo original.
     * HOG entrega histogramas de gradientes orientados somados a descritores de
     * cor: continua sendo um vetor de numeros alimentando a mesma MLP, sem
     * nenhuma camada convolucional nem modelo pre-treinado.
     */
    enum Entrada {
        PIXELS, HOG;

        /** @return numero de componentes do vetor de entrada */
        int dimensao() {
            if (this == PIXELS) {
                return LARGURA * ALTURA * (RGB ? 3 : 1);
            }
            int celulas = HOG_LADO / HOG_CELULA;
            int blocos = celulas - HOG_BLOCO + 1;
            return blocos * blocos * HOG_BLOCO * HOG_BLOCO * HOG_BINS
                    + COR_GRADE * COR_GRADE * 3
                    + 3 * COR_BINS;
        }

        /** @return descricao curta usada nas tabelas do relatorio */
        String descricao() {
            return this == PIXELS
                    ? LARGURA + "x" + ALTURA + (RGB ? " RGB" : " cinza") + " (pixels)"
                    : "HOG " + HOG_LADO + "x" + HOG_LADO + " + cor";
        }
    }

    // =====================================================================
    // 2. TIPOS AUXILIARES
    // =====================================================================

    /**
     * Funcoes de ativacao disponiveis para as camadas ocultas e de saida.
     *
     * <p>SOFTMAX e um caso especial: nao e aplicada elemento a elemento, e sim
     * sobre todo o vetor da camada de saida (ver {@link #softmax}). Os metodos
     * {@code f} e {@code derivative} existem apenas para manter a interface do
     * enum; quando a saida e SOFTMAX o gradiente usado e (p - y), resultado
     * analitico da composicao softmax + entropia cruzada.
     */
    enum Activation {
        SIGMOID, TANH, RELU, LEAKY_RELU, SOFTMAX;

        /**
         * Aplica a funcao de ativacao ao potencial do neuronio.
         *
         * @param z soma ponderada das entradas mais o bias
         * @return valor de ativacao
         */
        double f(double z) {
            return switch (this) {
                case SIGMOID -> 1.0 / (1.0 + Math.exp(-z));
                case TANH -> Math.tanh(z);
                case RELU -> Math.max(0, z);
                case LEAKY_RELU -> z >= 0 ? z : 0.01 * z;
                case SOFTMAX -> z; // tratado vetorialmente em forward()
            };
        }

        /**
         * Calcula a derivada da ativacao em relacao ao potencial z.
         *
         * @param z potencial antes da ativacao
         * @return derivada usada no calculo dos gradientes
         */
        double derivative(double z) {
            return switch (this) {
                case SIGMOID -> f(z) * (1 - f(z));
                case TANH -> 1 - f(z) * f(z);
                case RELU -> z > 0 ? 1 : 0;
                case LEAKY_RELU -> z >= 0 ? 1 : 0.01;
                case SOFTMAX -> 1; // ja embutida no gradiente (p - y)
            };
        }
    }

    /**
     * Uma amostra do conjunto de dados.
     *
     * @param x vetor de caracteristicas (pixels normalizados)
     * @param label indice da classe real
     * @param origem caminho do arquivo de origem (usado na demonstracao)
     * @param espelhada true quando a amostra foi gerada por espelhamento horizontal
     */
    record Sample(double[] x, int label, Path origem, boolean espelhada) {
        Sample(double[] x, int label) {
            this(x, label, null, false);
        }
    }

    /**
     * Base de dados carregada.
     *
     * @param samples amostras rotuladas
     * @param classes nomes das classes na ordem dos indices
     */
    record Dataset(List<Sample> samples, List<String> classes) {}

    /**
     * Divisao estratificada da base.
     *
     * @param treino conjunto de treinamento
     * @param validacao conjunto de validacao (escolha de hiperparametros)
     * @param teste conjunto de teste (usado uma unica vez, na avaliacao final)
     */
    record Split(List<Sample> treino, List<Sample> validacao, List<Sample> teste) {}

    /**
     * Padronizacao z-score por caracteristica, estimada SOMENTE no treino.
     *
     * @param mean media de cada entrada
     * @param std desvio padrao de cada entrada (minimo 1e-8)
     */
    record Normalizer(double[] mean, double[] std) {
        /**
         * Aplica a padronizacao no proprio vetor.
         *
         * @param x vetor de entrada, modificado no lugar
         * @return o mesmo vetor, ja padronizado
         */
        double[] apply(double[] x) {
            for (int i = 0; i < x.length; i++) {
                x[i] = (x[i] - mean[i]) / std[i];
            }
            return x;
        }
    }

    /**
     * Modelo recuperado do armazenamento, com tudo que a predicao precisa.
     *
     * @param network rede treinada
     * @param classes nomes das classes
     * @param width largura usada no pre-processamento
     * @param height altura usada no pre-processamento
     * @param rgb modo de cor usado no pre-processamento
     * @param norm padronizacao aprendida no treino (pode ser nula)
     * @param entrada representacao usada no vetor de entrada
     */
    record SavedModel(MLP network, List<String> classes, int width, int height,
                      boolean rgb, Normalizer norm, Entrada entrada) {}

    /**
     * Configuracao de um experimento.
     *
     * @param nome identificacao curta usada nos arquivos e tabelas
     * @param ocultas quantidade de neuronios de cada camada oculta
     * @param taxa taxa de aprendizagem inicial
     * @param epocas numero de epocas
     * @param lote tamanho do minilote
     * @param momento fator de momento (0 desliga)
     * @param l2 coeficiente de regularizacao L2 (0 desliga)
     * @param decaimento decaimento da taxa: lr_e = taxa / (1 + decaimento * (e-1))
     * @param oculta ativacao das camadas ocultas
     * @param saida ativacao da camada de saida
     * @param aumento true para espelhar horizontalmente o conjunto de treino
     * @param dropout probabilidade de desligar cada neuronio oculto no treino
     * @param entrada representacao usada no vetor de entrada
     * @param nota o que esta versao mudou em relacao a anterior
     */
    record Config(String nome, int[] ocultas, double taxa, int epocas, int lote,
                  double momento, double l2, double decaimento,
                  Activation oculta, Activation saida, boolean aumento,
                  double dropout, Entrada entrada, String nota) {

        /** @return descricao textual da arquitetura, ex.: "3072-256-128-10" */
        String arquitetura(int entradas, int saidas) {
            StringBuilder sb = new StringBuilder().append(entradas);
            for (int h : ocultas) {
                sb.append('-').append(h);
            }
            return sb.append('-').append(saidas).toString();
        }
    }

    /**
     * Registro de uma epoca de treinamento (usado nas curvas de aprendizagem).
     *
     * @param epoca numero da epoca, a partir de 1
     * @param taxa taxa de aprendizagem efetiva na epoca
     * @param perdaTreino perda media no conjunto de treinamento
     * @param perdaValidacao perda media no conjunto de validacao
     * @param acuraciaTreino acuracia no conjunto de treinamento
     * @param acuraciaValidacao acuracia no conjunto de validacao
     * @param f1Validacao F1-score macro no conjunto de validacao
     * @param segundos tempo acumulado de treinamento
     */
    record EpochLog(int epoca, double taxa, double perdaTreino, double perdaValidacao,
                    double acuraciaTreino, double acuraciaValidacao,
                    double f1Validacao, double segundos) {}

    /**
     * Saida da rede para uma amostra.
     *
     * @param classe indice da classe prevista
     * @param confianca ativacao da classe prevista (probabilidade, se softmax)
     * @param escores vetor completo de ativacoes de saida
     */
    record Prediction(int classe, double confianca, double[] escores) {}

    /**
     * Resultado completo de um experimento, usado na tabela comparativa.
     *
     * @param cfg configuracao avaliada
     * @param net rede treinada
     * @param validacao metricas no conjunto de validacao
     * @param perdaValidacao perda no conjunto de validacao
     * @param segundos tempo total de treinamento
     * @param historico registro epoca a epoca
     */
    record Result(Config cfg, MLP net, Metrics validacao, double perdaValidacao,
                  double segundos, List<EpochLog> historico) {}

    // =====================================================================
    // 3. ESTADO DA REDE
    // =====================================================================

    /** Dimensoes das camadas, incluindo entrada e saida. */
    final int[] sizes;
    /** w[l][j][i]: peso entre o neuronio i da camada l-1 e o neuronio j da camada l. */
    final double[][][] w;
    /** b[l][j]: bias do neuronio j da camada l. */
    final double[][] b;
    /** Velocidades do momento, com a mesma forma de w e b. */
    final double[][][] vw;
    final double[][] vb;
    final Activation hidden, output;
    final double rate;
    final Random rng;
    /** Perda media por epoca (mantido para compatibilidade com a visualizacao). */
    final List<Double> history = new ArrayList<>();
    /** Registro detalhado por epoca. */
    final List<EpochLog> log = new ArrayList<>();
    /** Epoca cujos pesos foram restaurados pela parada antecipada (0 = nenhuma). */
    int melhorEpoca = 0;
    /** Melhor F1-score macro de validacao observado durante o treinamento. */
    double melhorF1 = Double.NaN;
    /** Contexto reutilizado por chamadas de conveniencia em thread unica. */
    private final Ctx padrao;

    /**
     * Inicializa a arquitetura, os vetores internos e os pesos aleatorios.
     * Usa inicializacao normal com escala He para ReLU e Glorot para as demais.
     *
     * @param sizes numero de neuronios de cada camada, incluindo entrada e saida
     * @param rate taxa de aprendizagem positiva
     * @param hidden funcao de ativacao das camadas ocultas
     * @param output funcao de ativacao da camada de saida
     * @param seed semente para reproducao da inicializacao e do embaralhamento
     */
    public MLP(int[] sizes, double rate, Activation hidden, Activation output, long seed) {
        if (sizes.length < 2 || Arrays.stream(sizes).anyMatch(n -> n <= 0)
                || !Double.isFinite(rate) || rate <= 0) {
            throw new IllegalArgumentException("Arquitetura ou taxa invalida");
        }
        this.sizes = sizes.clone();
        this.rate = rate;
        this.hidden = hidden;
        this.output = output;
        this.rng = new Random(seed);
        int L = sizes.length;
        w = new double[L][][];
        b = new double[L][];
        vw = new double[L][][];
        vb = new double[L][];
        for (int l = 1; l < L; l++) {
            w[l] = new double[sizes[l]][sizes[l - 1]];
            b[l] = new double[sizes[l]];
            vw[l] = new double[sizes[l]][sizes[l - 1]];
            vb[l] = new double[sizes[l]];
            Activation act = activation(l);
            // He para ativacoes do tipo ReLU; Glorot (Xavier) para as demais.
            double scale = (act == Activation.RELU || act == Activation.LEAKY_RELU)
                    ? Math.sqrt(2.0 / sizes[l - 1])
                    : Math.sqrt(2.0 / (sizes[l - 1] + sizes[l]));
            for (double[] row : w[l]) {
                for (int i = 0; i < row.length; i++) {
                    row[i] = rng.nextGaussian() * scale;
                }
            }
        }
        this.padrao = new Ctx(true, seed);
    }

    /**
     * Seleciona a ativacao correspondente a camada informada.
     *
     * @param l indice da camada nao pertencente a entrada
     * @return ativacao oculta ou de saida
     */
    Activation activation(int l) {
        return l == sizes.length - 1 ? output : hidden;
    }

    /**
     * Area de trabalho de uma thread: ativacoes, potenciais, gradientes locais e
     * acumuladores de gradiente. Cada thread possui o seu proprio contexto, o que
     * torna o treinamento paralelo seguro e deterministico.
     */
    final class Ctx {
        final double[][] a, z, delta;
        /** Mascara de dropout da camada: 0 para o neuronio desligado, 1/(1-p) para o ativo. */
        final double[][] mask;
        final double[][][] gw;
        final double[][] gb;
        /** Gerador proprio da thread; semeado de forma deterministica. */
        final Random rnd;

        /**
         * @param comGradientes true para alocar os acumuladores de gradiente
         * @param semente semente do gerador usado pelo dropout
         */
        Ctx(boolean comGradientes, long semente) {
            int L = sizes.length;
            a = new double[L][];
            z = new double[L][];
            delta = new double[L][];
            mask = new double[L][];
            rnd = new Random(semente);
            gw = comGradientes ? new double[L][][] : null;
            gb = comGradientes ? new double[L][] : null;
            for (int l = 0; l < L; l++) {
                a[l] = new double[sizes[l]];
                z[l] = new double[sizes[l]];
                delta[l] = new double[sizes[l]];
                mask[l] = new double[sizes[l]];
                if (comGradientes && l > 0) {
                    gw[l] = new double[sizes[l]][sizes[l - 1]];
                    gb[l] = new double[sizes[l]];
                }
            }
        }

        /** Zera os acumuladores antes de processar um novo minilote. */
        void limpar() {
            for (int l = 1; l < sizes.length; l++) {
                for (double[] row : gw[l]) {
                    Arrays.fill(row, 0);
                }
                Arrays.fill(gb[l], 0);
            }
        }
    }

    // =====================================================================
    // 4. PROPAGACAO DIRETA E RETROPROPAGACAO
    // =====================================================================

    /**
     * Normaliza um vetor de potenciais em probabilidades pela funcao softmax.
     * Subtrai o maximo antes da exponencial para evitar estouro numerico.
     *
     * @param z potenciais da camada de saida
     * @param out vetor de destino com as probabilidades
     */
    static void softmax(double[] z, double[] out) {
        double max = z[0];
        for (double v : z) {
            max = Math.max(max, v);
        }
        double soma = 0;
        for (int j = 0; j < z.length; j++) {
            out[j] = Math.exp(z[j] - max);
            soma += out[j];
        }
        for (int j = 0; j < z.length; j++) {
            out[j] /= soma;
        }
    }

    /**
     * Executa a propagacao direta usando o contexto informado: z = W*a + b e a = f(z).
     *
     * @param x vetor de entrada com a dimensao esperada
     * @param c contexto de trabalho da thread
     * @return referencia interna para as ativacoes da camada de saida
     */
    double[] forward(double[] x, Ctx c) {
        return forward(x, c, 0);
    }

    /**
     * Executa a propagacao direta, opcionalmente aplicando dropout invertido nas
     * camadas ocultas.
     *
     * <p>Dropout invertido: durante o treinamento cada neuronio oculto e
     * desligado com probabilidade p e os sobreviventes sao multiplicados por
     * 1/(1-p). Assim a soma esperada que chega a camada seguinte nao muda e a
     * inferencia (dropout = 0) nao precisa de nenhuma correcao.
     *
     * @param x vetor de entrada com a dimensao esperada
     * @param c contexto de trabalho da thread
     * @param dropout probabilidade de desligar um neuronio oculto; 0 desativa
     * @return referencia interna para as ativacoes da camada de saida
     */
    double[] forward(double[] x, Ctx c, double dropout) {
        if (x.length != sizes[0]) {
            throw new IllegalArgumentException("Dimensao da entrada incorreta");
        }
        System.arraycopy(x, 0, c.a[0], 0, x.length);
        int L = sizes.length - 1;
        double escala = dropout > 0 ? 1.0 / (1.0 - dropout) : 1.0;
        for (int l = 1; l <= L; l++) {
            double[] prev = c.a[l - 1];
            for (int j = 0; j < sizes[l]; j++) {
                double[] row = w[l][j];
                double soma = b[l][j];
                for (int i = 0; i < prev.length; i++) {
                    soma += row[i] * prev[i];
                }
                c.z[l][j] = soma;
            }
            if (l == L && output == Activation.SOFTMAX) {
                softmax(c.z[L], c.a[L]);
            } else {
                Activation act = activation(l);
                for (int j = 0; j < sizes[l]; j++) {
                    c.a[l][j] = act.f(c.z[l][j]);
                }
            }
            if (dropout > 0 && l < L) {
                for (int j = 0; j < sizes[l]; j++) {
                    double m = c.rnd.nextDouble() < dropout ? 0 : escala;
                    c.mask[l][j] = m;
                    c.a[l][j] *= m;
                }
            }
        }
        return c.a[L];
    }

    /**
     * Propagacao direta em thread unica, preservando a interface original.
     *
     * @param x vetor de caracteristicas
     * @return copia das ativacoes da camada de saida
     */
    public double[] forward(double[] x) {
        return forward(x, padrao, 0).clone();
    }

    /**
     * Calcula a perda de uma amostra e acumula os gradientes no contexto.
     *
     * <p>Com saida SOFTMAX a perda e a entropia cruzada e o gradiente da camada
     * de saida e exatamente (p - y). Com qualquer outra saida mantem-se a perda
     * quadratica (metade do erro ao quadrado) do codigo original.
     *
     * @param s amostra rotulada
     * @param c contexto da thread
     * @return perda da amostra
     */
    double backprop(Sample s, Ctx c) {
        return backprop(s, c, 0);
    }

    /**
     * Versao com dropout: a mesma mascara sorteada na ida e aplicada na volta.
     *
     * @param s amostra rotulada
     * @param c contexto da thread
     * @param dropout probabilidade de desligamento nas camadas ocultas
     * @return perda da amostra
     */
    double backprop(Sample s, Ctx c, double dropout) {
        double[] p = forward(s.x(), c, dropout);
        int L = sizes.length - 1;
        if (s.label() < 0 || s.label() >= sizes[L]) {
            throw new IllegalArgumentException("Classe invalida");
        }
        double loss;
        if (output == Activation.SOFTMAX) {
            loss = -Math.log(Math.max(1e-12, p[s.label()]));
            for (int j = 0; j < sizes[L]; j++) {
                c.delta[L][j] = p[j] - (j == s.label() ? 1 : 0);
            }
        } else {
            loss = 0;
            for (int j = 0; j < sizes[L]; j++) {
                double erro = p[j] - (j == s.label() ? 1 : 0);
                loss += 0.5 * erro * erro;
                c.delta[L][j] = erro * output.derivative(c.z[L][j]);
            }
        }
        // Retropropaga o gradiente da saida para as camadas ocultas.
        for (int l = L - 1; l >= 1; l--) {
            for (int i = 0; i < sizes[l]; i++) {
                double soma = 0;
                for (int j = 0; j < sizes[l + 1]; j++) {
                    soma += w[l + 1][j][i] * c.delta[l + 1][j];
                }
                // O neuronio desligado na ida nao recebe gradiente na volta.
                c.delta[l][i] = soma * hidden.derivative(c.z[l][i])
                        * (dropout > 0 ? c.mask[l][i] : 1.0);
            }
        }
        // Acumula dL/dw = delta * a_anterior e dL/db = delta.
        for (int l = 1; l <= L; l++) {
            double[] prev = c.a[l - 1];
            for (int j = 0; j < sizes[l]; j++) {
                double d = c.delta[l][j];
                if (d == 0) {
                    continue;
                }
                double[] g = c.gw[l][j];
                for (int i = 0; i < prev.length; i++) {
                    g[i] += d * prev[i];
                }
                c.gb[l][j] += d;
            }
        }
        return loss;
    }

    /**
     * Treina a rede com uma unica amostra (SGD puro), mantendo a interface original.
     *
     * @param s amostra rotulada
     * @return perda da amostra antes da atualizacao dos pesos
     */
    public double trainSample(Sample s) {
        padrao.limpar();
        double loss = backprop(s, padrao);
        aplicarGradientes(List.of(padrao), 1, rate, 0, 0);
        return loss;
    }

    /**
     * Aplica os gradientes acumulados nos contextos: media no lote, regularizacao
     * L2 e atualizacao com momento (v = momento*v - lr*g; w = w + v).
     *
     * @param ctxs contextos cujos gradientes serao somados, sempre na mesma ordem
     * @param tamanhoLote numero de amostras do minilote
     * @param lr taxa de aprendizagem efetiva
     * @param momento fator de momento
     * @param l2 coeficiente de regularizacao L2
     */
    void aplicarGradientes(List<Ctx> ctxs, int tamanhoLote, double lr, double momento, double l2) {
        double escala = 1.0 / tamanhoLote;
        for (int l = 1; l < sizes.length; l++) {
            for (int j = 0; j < sizes[l]; j++) {
                double[] wl = w[l][j], vl = vw[l][j];
                for (int i = 0; i < wl.length; i++) {
                    double g = 0;
                    for (Ctx c : ctxs) {
                        g += c.gw[l][j][i];
                    }
                    g = g * escala + l2 * wl[i];
                    vl[i] = momento * vl[i] - lr * g;
                    wl[i] += vl[i];
                }
                double gb = 0;
                for (Ctx c : ctxs) {
                    gb += c.gb[l][j];
                }
                vb[l][j] = momento * vb[l][j] - lr * gb * escala;
                b[l][j] += vb[l][j];
            }
        }
    }

    /**
     * Treina a rede por varias epocas, mantendo a interface original (SGD puro,
     * sem conjunto de validacao). Mantido para compatibilidade.
     *
     * @param data conjunto de treinamento nao vazio
     * @param epochs quantidade positiva de epocas
     */
    public void train(List<Sample> data, int epochs) {
        Config cfg = new Config("compat", new int[0], rate, epochs, 1, 0, 0, 0,
                hidden, output, false, 0, Entrada.PIXELS, "modo compatibilidade");
        fit(data, null, cfg, null);
    }

    /**
     * Treinamento completo: minilotes paralelos, momento, L2, decaimento da taxa
     * e avaliacao do conjunto de validacao ao final de cada epoca.
     *
     * @param treino conjunto de treinamento nao vazio
     * @param validacao conjunto de validacao, ou null para omitir a avaliacao
     * @param cfg hiperparametros do experimento
     * @param classes nomes das classes (apenas para mensagens), pode ser nulo
     */
    void fit(List<Sample> treino, List<Sample> validacao, Config cfg, List<String> classes) {
        if (treino.isEmpty() || cfg.epocas() <= 0) {
            throw new IllegalArgumentException("Dataset vazio ou epocas invalidas");
        }
        int lote = Math.max(1, cfg.lote());
        int threads = Math.min(THREADS, Math.max(1, lote));
        List<Ctx> ctxs = new ArrayList<>();
        for (int t = 0; t < threads; t++) {
            // Semente distinta por thread, derivada da semente global: o dropout
            // continua reproduzivel porque cada thread sempre recebe a mesma fatia.
            ctxs.add(new Ctx(true, SEMENTE * 1000L + t));
        }
        ExecutorService pool = threads > 1 ? Executors.newFixedThreadPool(threads) : null;
        List<Sample> embaralhado = new ArrayList<>(treino);
        long inicio = System.nanoTime();
        // Parada antecipada: guarda a fotografia dos pesos da melhor epoca de
        // validacao e a restaura no final, descartando as epocas em que a rede
        // apenas decorou o treino.
        double[][][] melhorW = null;
        double[][] melhorB = null;
        try {
            for (int e = 1; e <= cfg.epocas(); e++) {
                double lr = cfg.taxa() / (1.0 + cfg.decaimento() * (e - 1));
                Collections.shuffle(embaralhado, rng);
                double perda = 0;
                for (int ini = 0; ini < embaralhado.size(); ini += lote) {
                    int fim = Math.min(embaralhado.size(), ini + lote);
                    List<Sample> batch = embaralhado.subList(ini, fim);
                    perda += processarLote(batch, ctxs, pool, threads, cfg.dropout());
                    aplicarGradientes(ctxs, batch.size(), lr, cfg.momento(), cfg.l2());
                }
                perda /= embaralhado.size();
                if (!Double.isFinite(perda)) {
                    throw new ArithmeticException("Erro divergiu; reduza a taxa de aprendizagem");
                }
                history.add(perda);
                double seg = (System.nanoTime() - inicio) / 1e9;
                // Avaliacao de validacao: nunca atualiza pesos.
                double accTreino = Double.NaN, accVal = Double.NaN;
                double f1Val = Double.NaN, perdaVal = Double.NaN;
                if (validacao != null && !validacao.isEmpty()) {
                    Prediction[] pv = inferAll(validacao);
                    Metrics mv = metricas(validacao, pv, sizes[sizes.length - 1]);
                    accVal = mv.accuracy;
                    f1Val = mv.macroF1;
                    perdaVal = perdaMedia(validacao, pv);
                    accTreino = acuraciaAmostrada(treino, 2000);
                }
                log.add(new EpochLog(e, lr, perda, perdaVal, accTreino, accVal, f1Val, seg));
                if (!Double.isNaN(f1Val) && (Double.isNaN(melhorF1) || f1Val > melhorF1)) {
                    melhorF1 = f1Val;
                    melhorEpoca = e;
                    melhorW = copiar(w);
                    melhorB = copiar(b);
                }
                if (e == 1 || e % 5 == 0 || e == cfg.epocas()) {
                    System.out.printf(Locale.ROOT,
                            "Epoca %3d/%d | lr %.5f | perda treino %.5f | perda val %.5f"
                            + " | acc treino %s | acc val %s | F1 val %s | %.1fs%n",
                            e, cfg.epocas(), lr, perda, perdaVal,
                            pct(accTreino), pct(accVal), pct(f1Val), seg);
                }
            }
        } finally {
            if (pool != null) {
                pool.shutdown();
            }
        }
        if (melhorW != null && melhorEpoca < cfg.epocas()) {
            restaurar(w, melhorW);
            restaurar(b, melhorB);
            System.out.printf(Locale.ROOT,
                    "Parada antecipada: pesos restaurados da epoca %d (F1 macro val = %s)%n",
                    melhorEpoca, pct(melhorF1));
        }
    }

    /**
     * Copia profunda de uma matriz tridimensional de pesos.
     *
     * @param origem matriz original
     * @return copia independente
     */
    static double[][][] copiar(double[][][] origem) {
        double[][][] destino = new double[origem.length][][];
        for (int l = 0; l < origem.length; l++) {
            if (origem[l] == null) {
                continue;
            }
            destino[l] = new double[origem[l].length][];
            for (int j = 0; j < origem[l].length; j++) {
                destino[l][j] = origem[l][j].clone();
            }
        }
        return destino;
    }

    /**
     * Copia profunda de uma matriz bidimensional de bias.
     *
     * @param origem matriz original
     * @return copia independente
     */
    static double[][] copiar(double[][] origem) {
        double[][] destino = new double[origem.length][];
        for (int l = 0; l < origem.length; l++) {
            destino[l] = origem[l] == null ? null : origem[l].clone();
        }
        return destino;
    }

    /**
     * Restaura os pesos a partir de uma fotografia.
     *
     * @param destino estrutura a sobrescrever
     * @param origem fotografia guardada
     */
    static void restaurar(double[][][] destino, double[][][] origem) {
        for (int l = 0; l < destino.length; l++) {
            if (destino[l] == null) {
                continue;
            }
            for (int j = 0; j < destino[l].length; j++) {
                System.arraycopy(origem[l][j], 0, destino[l][j], 0, destino[l][j].length);
            }
        }
    }

    /**
     * Restaura os bias a partir de uma fotografia.
     *
     * @param destino estrutura a sobrescrever
     * @param origem fotografia guardada
     */
    static void restaurar(double[][] destino, double[][] origem) {
        for (int l = 0; l < destino.length; l++) {
            if (destino[l] != null) {
                System.arraycopy(origem[l], 0, destino[l], 0, destino[l].length);
            }
        }
    }

    /**
     * Distribui um minilote entre as threads e acumula os gradientes.
     *
     * <p>Cada thread usa o seu proprio contexto e as somas sao realizadas sempre
     * na mesma ordem (contexto 0, 1, 2, ...), o que mantem o resultado
     * reproduzivel independentemente da ordem de escalonamento.
     *
     * @param batch amostras do minilote
     * @param ctxs contextos disponiveis
     * @param pool executor ou null para execucao sequencial
     * @param threads numero de fatias
     * @param dropout probabilidade de desligamento nas camadas ocultas; 0 desativa
     * @return soma das perdas do minilote
     */
    private double processarLote(List<Sample> batch, List<Ctx> ctxs,
                                 ExecutorService pool, int threads, double dropout) {
        for (Ctx c : ctxs) {
            c.limpar();
        }
        if (pool == null || batch.size() < threads * 2) {
            double soma = 0;
            for (Sample s : batch) {
                soma += backprop(s, ctxs.get(0), dropout);
            }
            return soma;
        }
        List<Callable<Double>> tarefas = new ArrayList<>();
        int porThread = (batch.size() + threads - 1) / threads;
        for (int t = 0; t < threads; t++) {
            int ini = t * porThread;
            int fim = Math.min(batch.size(), ini + porThread);
            if (ini >= fim) {
                break;
            }
            Ctx c = ctxs.get(t);
            List<Sample> fatia = batch.subList(ini, fim);
            tarefas.add(() -> {
                double soma = 0;
                for (Sample s : fatia) {
                    soma += backprop(s, c, dropout);
                }
                return soma;
            });
        }
        try {
            double soma = 0;
            for (Future<Double> f : pool.invokeAll(tarefas)) {
                soma += f.get();
            }
            return soma;
        } catch (Exception ex) {
            throw new RuntimeException("Falha no treinamento paralelo", ex);
        }
    }

    // =====================================================================
    // 5. INFERENCIA E METRICAS
    // =====================================================================

    /**
     * Encontra o indice da maior ativacao; em empate mantem o primeiro indice.
     *
     * @param v vetor nao vazio de ativacoes
     * @return indice do maior valor
     */
    static int argmax(double[] v) {
        int k = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[k]) {
                k = i;
            }
        }
        return k;
    }

    /**
     * Classifica uma entrada pelo neuronio de saida com maior ativacao.
     *
     * @param x vetor de caracteristicas
     * @return indice da classe prevista
     */
    public int predict(double[] x) {
        return argmax(forward(x, padrao));
    }

    /**
     * Classifica um conjunto inteiro em paralelo, sem alterar os pesos.
     *
     * @param data amostras a classificar
     * @return previsao, confianca e escores de cada amostra, na ordem da lista
     */
    public Prediction[] inferAll(List<Sample> data) {
        ThreadLocal<Ctx> local = ThreadLocal.withInitial(() -> new Ctx(false, SEMENTE));
        Prediction[] saida = new Prediction[data.size()];
        IntStream.range(0, data.size()).parallel().forEach(i -> {
            double[] p = forward(data.get(i).x(), local.get()).clone();
            int k = argmax(p);
            saida[i] = new Prediction(k, p[k], p);
        });
        return saida;
    }

    /**
     * Acuracia estimada em uma amostragem do conjunto, para acompanhar o
     * sobreajuste sem pagar o custo de avaliar todo o treino a cada epoca.
     *
     * @param data conjunto de origem
     * @param maximo numero maximo de amostras avaliadas
     * @return proporcao de acertos
     */
    double acuraciaAmostrada(List<Sample> data, int maximo) {
        int n = Math.min(maximo, data.size());
        if (n == 0) {
            return Double.NaN;
        }
        // Amostragem por passo fixo: a lista de treino vem agrupada por classe,
        // entao pegar os primeiros N cobriria apenas as primeiras classes.
        int passo = Math.max(1, data.size() / n);
        List<Sample> sub = new ArrayList<>(n);
        for (int i = 0; i < data.size() && sub.size() < n; i += passo) {
            sub.add(data.get(i));
        }
        n = sub.size();
        Prediction[] p = inferAll(sub);
        int acertos = 0;
        for (int i = 0; i < n; i++) {
            if (p[i].classe() == sub.get(i).label()) {
                acertos++;
            }
        }
        return n == 0 ? Double.NaN : (double) acertos / n;
    }

    /**
     * Perda media de um conjunto ja classificado.
     *
     * @param data amostras avaliadas
     * @param p previsoes correspondentes
     * @return entropia cruzada media (softmax) ou erro quadratico medio
     */
    double perdaMedia(List<Sample> data, Prediction[] p) {
        double soma = 0;
        for (int i = 0; i < data.size(); i++) {
            double[] s = p[i].escores();
            int y = data.get(i).label();
            if (output == Activation.SOFTMAX) {
                soma += -Math.log(Math.max(1e-12, s[y]));
            } else {
                for (int j = 0; j < s.length; j++) {
                    double e = s[j] - (j == y ? 1 : 0);
                    soma += 0.5 * e * e;
                }
            }
        }
        return data.isEmpty() ? Double.NaN : soma / data.size();
    }

    /**
     * Monta a matriz de confusao e todas as metricas derivadas.
     *
     * @param data amostras avaliadas
     * @param p previsoes correspondentes
     * @param n numero de classes
     * @return metricas do conjunto
     */
    static Metrics metricas(List<Sample> data, Prediction[] p, int n) {
        long[][] counts = new long[n][n];
        for (int i = 0; i < data.size(); i++) {
            counts[data.get(i).label()][p[i].classe()]++;
        }
        return new Metrics(counts);
    }

    /**
     * Avalia o modelo sem alterar os seus pesos.
     *
     * @param data conjunto a avaliar
     * @return matriz de confusao e todas as metricas derivadas
     */
    public Metrics evaluate(List<Sample> data) {
        return metricas(data, inferAll(data), sizes[sizes.length - 1]);
    }

    /**
     * Calcula a acuracia em percentual, preservando a interface original.
     *
     * @param data conjunto a avaliar
     * @return percentual de acertos, ou NaN quando vazio
     */
    public double accuracy(List<Sample> data) {
        return 100.0 * evaluate(data).accuracy;
    }

    /**
     * Metricas multiclasse one-vs-rest. Linhas = classes reais; colunas = previstas.
     */
    public static final class Metrics {
        public final long[][] matrix;
        /** Matriz normalizada por classe real (cada linha soma 1, ou 0 se vazia). */
        public final double[][] normalized;
        public final long[] support, predicted;
        public final double[] precision, recall, f1, specificity;
        public final long total, correct;
        public final double accuracy, balancedAccuracy;
        public final double macroPrecision, macroRecall, macroF1, macroSpecificity;
        public final double weightedPrecision, weightedRecall, weightedF1;

        /**
         * Calcula as metricas a partir de uma matriz quadrada de contagens.
         *
         * <p>Precisao = VP/(VP+FP); revocacao = VP/(VP+FN); F1 = 2PR/(P+R);
         * especificidade = VN/(VN+FP). A acuracia balanceada e a media do recall
         * das classes com suporte real positivo. A media macro inclui todas as
         * classes; a ponderada usa o suporte como peso. Denominadores iguais a
         * zero produzem 0 na metrica da classe (ver {@link #ratio}).
         *
         * @param counts matriz de confusao com contagens nao negativas
         */
        public Metrics(long[][] counts) {
            int n = counts.length;
            if (n == 0) {
                throw new IllegalArgumentException("Matriz vazia");
            }
            matrix = new long[n][n];
            normalized = new double[n][n];
            support = new long[n];
            predicted = new long[n];
            precision = new double[n];
            recall = new double[n];
            f1 = new double[n];
            specificity = new double[n];
            long sum = 0, hits = 0;
            for (int i = 0; i < n; i++) {
                if (counts[i].length != n) {
                    throw new IllegalArgumentException("Matriz nao quadrada");
                }
                for (int j = 0; j < n; j++) {
                    long v = counts[i][j];
                    if (v < 0) {
                        throw new IllegalArgumentException("Contagem negativa");
                    }
                    matrix[i][j] = v;
                    support[i] += v;
                    predicted[j] += v;
                    sum += v;
                    if (i == j) {
                        hits += v;
                    }
                }
            }
            total = sum;
            correct = hits;
            double p = 0, r = 0, f = 0, sp = 0, wp = 0, wr = 0, wf = 0;
            int present = 0;
            for (int i = 0; i < n; i++) {
                long tp = matrix[i][i];
                long fp = predicted[i] - tp;
                long fn = support[i] - tp;
                long tn = sum - tp - fp - fn;
                precision[i] = ratio(tp, predicted[i]);
                recall[i] = ratio(tp, support[i]);
                f1[i] = ratio(2 * precision[i] * recall[i], precision[i] + recall[i]);
                specificity[i] = ratio(tn, tn + fp);
                for (int j = 0; j < n; j++) {
                    normalized[i][j] = support[i] == 0 ? 0 : (double) matrix[i][j] / support[i];
                }
                p += precision[i];
                f += f1[i];
                sp += specificity[i];
                if (support[i] > 0) {
                    r += recall[i];
                    present++;
                }
                wp += support[i] * precision[i];
                wr += support[i] * recall[i];
                wf += support[i] * f1[i];
            }
            accuracy = sum == 0 ? Double.NaN : (double) hits / sum;
            macroPrecision = sum == 0 ? Double.NaN : p / n;
            macroRecall = sum == 0 ? Double.NaN : r / n;
            macroF1 = sum == 0 ? Double.NaN : f / n;
            macroSpecificity = sum == 0 ? Double.NaN : sp / n;
            balancedAccuracy = present == 0 ? Double.NaN : r / present;
            weightedPrecision = sum == 0 ? Double.NaN : wp / sum;
            weightedRecall = sum == 0 ? Double.NaN : wr / sum;
            weightedF1 = sum == 0 ? Double.NaN : wf / sum;
        }

        /**
         * Divisao segura; metricas por classe indefinidas recebem zero.
         *
         * @param a numerador
         * @param b denominador
         * @return quociente ou zero se o denominador for zero
         */
        private static double ratio(double a, double b) {
            return b == 0 ? 0 : a / b;
        }

        /**
         * Localiza o par (classe real, classe prevista) mais confundido.
         *
         * @return vetor {real, previsto, contagem} ou null se nao houver erros
         */
        public long[] maiorConfusao() {
            long[] melhor = null;
            for (int i = 0; i < matrix.length; i++) {
                for (int j = 0; j < matrix.length; j++) {
                    if (i != j && (melhor == null || matrix[i][j] > melhor[2])) {
                        melhor = new long[] {i, j, matrix[i][j]};
                    }
                }
            }
            return melhor != null && melhor[2] > 0 ? melhor : null;
        }
    }

    /**
     * Formata uma proporcao como percentual com duas casas decimais.
     *
     * @param x proporcao entre zero e um, ou NaN
     * @return percentual formatado ou N/D
     */
    static String pct(double x) {
        return Double.isNaN(x) ? "N/D" : String.format(Locale.ROOT, "%.2f%%", 100 * x);
    }

    /**
     * Imprime as metricas globais, as matrizes de confusao e as metricas por classe.
     *
     * @param title identificacao do conjunto avaliado
     * @param m resultados calculados
     * @param names nomes das classes na ordem da matriz
     */
    static void printMetrics(String title, Metrics m, List<String> names) {
        System.out.println("\n=== " + title + " ===");
        System.out.printf("Amostras: %d | Acertos: %d | Erros: %d%n",
                m.total, m.correct, m.total - m.correct);
        System.out.println("Acuracia: " + pct(m.accuracy)
                + " | Acuracia balanceada: " + pct(m.balancedAccuracy));
        if (m.total == 0) {
            System.out.println("Sem amostras para avaliacao.");
            return;
        }
        System.out.println("Matriz de confusao - contagens (real x previsto): " + names);
        for (int i = 0; i < m.matrix.length; i++) {
            System.out.printf("%-12s %s%n", names.get(i), Arrays.toString(m.matrix[i]));
        }
        System.out.println("Matriz de confusao - normalizada por classe real (%):");
        for (int i = 0; i < m.normalized.length; i++) {
            StringBuilder sb = new StringBuilder();
            for (double v : m.normalized[i]) {
                sb.append(String.format(Locale.ROOT, "%6.1f", 100 * v));
            }
            System.out.printf("%-12s %s%n", names.get(i), sb);
        }
        System.out.printf("%-14s %11s %11s %11s %13s %9s%n",
                "Classe", "Precision", "Recall", "F1-score", "Especificid.", "Suporte");
        for (int i = 0; i < names.size(); i++) {
            System.out.printf("%-14s %11s %11s %11s %13s %9d%n", names.get(i),
                    pct(m.precision[i]), pct(m.recall[i]), pct(m.f1[i]),
                    pct(m.specificity[i]), m.support[i]);
        }
        System.out.printf("%-14s %11s %11s %11s %13s%n", "Macro",
                pct(m.macroPrecision), pct(m.macroRecall), pct(m.macroF1), pct(m.macroSpecificity));
        System.out.printf("%-14s %11s %11s %11s%n", "Ponderada",
                pct(m.weightedPrecision), pct(m.weightedRecall), pct(m.weightedF1));
        long[] pior = m.maiorConfusao();
        if (pior != null) {
            System.out.printf("Par mais confundido: %s previsto como %s (%d casos)%n",
                    names.get((int) pior[0]), names.get((int) pior[1]), pior[2]);
        }
        if (Arrays.stream(m.support).anyMatch(v -> v == 0)) {
            System.out.println("Aviso: classes sem suporte; a acuracia balanceada ignora essas classes.");
        }
    }

    // =====================================================================
    // 6. LEITURA, PRE-PROCESSAMENTO E DIVISAO DA BASE
    // =====================================================================

    /**
     * Carrega e redimensiona uma imagem por interpolacao bilinear.
     * Normaliza os canais para [0,1] e organiza os pixels em ordem de linhas.
     *
     * @param path caminho da imagem
     * @param width largura desejada
     * @param height altura desejada
     * @param rgb true para tres canais RGB; false para escala de cinza
     * @return vetor de pixels normalizados
     * @throws Exception se a imagem nao puder ser processada
     */
    static double[] readImage(Path path, int width, int height, boolean rgb) throws Exception {
        return pixelsDe(redimensionar(path, width, height, false), rgb);
    }

    /**
     * Decodifica a imagem e a redimensiona por interpolacao bilinear.
     *
     * @param path caminho do arquivo
     * @param width largura desejada
     * @param height altura desejada
     * @param espelhar true para espelhar horizontalmente (aumento de dados)
     * @return imagem RGB no tamanho pedido
     * @throws Exception se a imagem nao puder ser decodificada
     */
    static BufferedImage redimensionar(Path path, int width, int height, boolean espelhar)
            throws Exception {
        BufferedImage source = ImageIO.read(path.toFile());
        if (source == null) {
            throw new IllegalArgumentException("Imagem nao suportada: " + path);
        }
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        // Largura negativa inverte a imagem no eixo horizontal.
        if (espelhar) {
            g.drawImage(source, width, 0, -width, height, null);
        } else {
            g.drawImage(source, 0, 0, width, height, null);
        }
        g.dispose();
        return img;
    }

    /**
     * Converte a imagem em um vetor de pixels normalizados em [0,1],
     * em ordem de linhas e com os canais intercalados.
     *
     * @param img imagem ja redimensionada
     * @param rgb true para tres canais; false para luminancia
     * @return vetor de caracteristicas
     */
    static double[] pixelsDe(BufferedImage img, boolean rgb) {
        int width = img.getWidth(), height = img.getHeight();
        double[] x = new double[Math.multiplyExact(
                Math.multiplyExact(width, height), rgb ? 3 : 1)];
        int k = 0;
        for (int y = 0; y < height; y++) {
            for (int i = 0; i < width; i++) {
                int p = img.getRGB(i, y), r = (p >> 16) & 255, gr = (p >> 8) & 255, bl = p & 255;
                if (rgb) {
                    x[k++] = r / 255.0;
                    x[k++] = gr / 255.0;
                    x[k++] = bl / 255.0;
                } else {
                    x[k++] = (0.299 * r + 0.587 * gr + 0.114 * bl) / 255.0;
                }
            }
        }
        return x;
    }

    /**
     * Extrai o descritor HOG (histogramas de gradientes orientados) somado a
     * descritores de cor.
     *
     * <p>HOG, em quatro passos: (1) converte para luminancia; (2) calcula o
     * gradiente de cada pixel por diferencas centrais, obtendo magnitude e
     * orientacao; (3) acumula a magnitude em histogramas de {@value #HOG_BINS}
     * faixas de orientacao, um por celula de {@value #HOG_CELULA}x{@value
     * #HOG_CELULA} pixels; (4) normaliza em blocos de {@value #HOG_BLOCO}x{@value
     * #HOG_BLOCO} celulas com passo 1, o que torna o descritor robusto a
     * mudancas de iluminacao e contraste.
     *
     * <p>A cor entra por dois caminhos complementares: a media RGB de cada
     * celula de uma grade {@value #COR_GRADE}x{@value #COR_GRADE}, que preserva
     * o arranjo espacial das cores, e um histograma global de {@value #COR_BINS}
     * faixas por canal, que resume a paleta da imagem inteira.
     *
     * @param img imagem {@value #HOG_LADO}x{@value #HOG_LADO} em RGB
     * @return vetor de caracteristicas
     */
    static double[] hogCorDe(BufferedImage img) {
        int n = HOG_LADO;
        double[] cinza = new double[n * n];
        int[] rgbs = img.getRGB(0, 0, n, n, null, 0, n);
        for (int i = 0; i < rgbs.length; i++) {
            int p = rgbs[i];
            cinza[i] = (0.299 * ((p >> 16) & 255) + 0.587 * ((p >> 8) & 255)
                    + 0.114 * (p & 255)) / 255.0;
        }
        // (1) e (2): gradiente por diferencas centrais.
        int celulas = n / HOG_CELULA;
        double[][][] hist = new double[celulas][celulas][HOG_BINS];
        for (int y = 1; y < n - 1; y++) {
            for (int x = 1; x < n - 1; x++) {
                double gx = cinza[y * n + x + 1] - cinza[y * n + x - 1];
                double gy = cinza[(y + 1) * n + x] - cinza[(y - 1) * n + x];
                double mag = Math.sqrt(gx * gx + gy * gy);
                if (mag == 0) {
                    continue;
                }
                // Orientacao sem sinal, em [0,180): bordas claro-escuro e
                // escuro-claro contam na mesma faixa.
                double ang = Math.toDegrees(Math.atan2(gy, gx));
                if (ang < 0) {
                    ang += 180;
                }
                if (ang >= 180) {
                    ang -= 180;
                }
                // (3) interpolacao linear entre as duas faixas vizinhas.
                double pos = ang * HOG_BINS / 180.0 - 0.5;
                int b0 = (int) Math.floor(pos);
                double peso = pos - b0;
                int b1 = Math.floorMod(b0 + 1, HOG_BINS);
                b0 = Math.floorMod(b0, HOG_BINS);
                int cy = Math.min(celulas - 1, y / HOG_CELULA);
                int cx = Math.min(celulas - 1, x / HOG_CELULA);
                hist[cy][cx][b0] += mag * (1 - peso);
                hist[cy][cx][b1] += mag * peso;
            }
        }
        // (4) normalizacao L2-Hys por bloco de celulas, com passo 1.
        int blocos = celulas - HOG_BLOCO + 1;
        double[] saida = new double[Entrada.HOG.dimensao()];
        int k = 0;
        for (int by = 0; by < blocos; by++) {
            for (int bx = 0; bx < blocos; bx++) {
                double soma = 0;
                for (int dy = 0; dy < HOG_BLOCO; dy++) {
                    for (int dx = 0; dx < HOG_BLOCO; dx++) {
                        for (double v : hist[by + dy][bx + dx]) {
                            soma += v * v;
                        }
                    }
                }
                double norma = Math.sqrt(soma + 1e-8);
                int inicio = k;
                for (int dy = 0; dy < HOG_BLOCO; dy++) {
                    for (int dx = 0; dx < HOG_BLOCO; dx++) {
                        for (double v : hist[by + dy][bx + dx]) {
                            saida[k++] = Math.min(0.2, v / norma);   // corte "Hys"
                        }
                    }
                }
                // Renormaliza depois do corte.
                double soma2 = 0;
                for (int i = inicio; i < k; i++) {
                    soma2 += saida[i] * saida[i];
                }
                double norma2 = Math.sqrt(soma2 + 1e-8);
                for (int i = inicio; i < k; i++) {
                    saida[i] /= norma2;
                }
            }
        }
        // Cor (a): media RGB por celula da grade.
        int lado = n / COR_GRADE;
        for (int gy = 0; gy < COR_GRADE; gy++) {
            for (int gx = 0; gx < COR_GRADE; gx++) {
                double sr = 0, sg = 0, sb = 0;
                for (int y = gy * lado; y < (gy + 1) * lado; y++) {
                    for (int x = gx * lado; x < (gx + 1) * lado; x++) {
                        int p = rgbs[y * n + x];
                        sr += (p >> 16) & 255;
                        sg += (p >> 8) & 255;
                        sb += p & 255;
                    }
                }
                double area = lado * lado * 255.0;
                saida[k++] = sr / area;
                saida[k++] = sg / area;
                saida[k++] = sb / area;
            }
        }
        // Cor (b): histograma global por canal, normalizado pelo total de pixels.
        double[] hr = new double[COR_BINS], hg = new double[COR_BINS], hb = new double[COR_BINS];
        for (int p : rgbs) {
            hr[((p >> 16) & 255) * COR_BINS / 256]++;
            hg[((p >> 8) & 255) * COR_BINS / 256]++;
            hb[(p & 255) * COR_BINS / 256]++;
        }
        double total = rgbs.length;
        for (int i = 0; i < COR_BINS; i++) {
            saida[k++] = hr[i] / total;
        }
        for (int i = 0; i < COR_BINS; i++) {
            saida[k++] = hg[i] / total;
        }
        for (int i = 0; i < COR_BINS; i++) {
            saida[k++] = hb[i] / total;
        }
        return saida;
    }

    /**
     * Extrai o vetor de entrada de uma imagem, na representacao escolhida.
     *
     * @param path caminho do arquivo
     * @param modo representacao desejada
     * @param espelhar true para espelhar a imagem antes de extrair
     * @return vetor de caracteristicas
     * @throws Exception se a imagem nao puder ser processada
     */
    static double[] extrair(Path path, Entrada modo, boolean espelhar) throws Exception {
        if (modo == Entrada.PIXELS) {
            return pixelsDe(redimensionar(path, LARGURA, ALTURA, espelhar), RGB);
        }
        return hogCorDe(redimensionar(path, HOG_LADO, HOG_LADO, espelhar));
    }

    /**
     * Espelha horizontalmente um vetor de imagem ja linearizado.
     * Usado como aumento de dados: o rotulo nao muda com o espelhamento.
     *
     * @param x vetor original em ordem de linhas
     * @param width largura da imagem
     * @param height altura da imagem
     * @param rgb modo de cor
     * @return novo vetor espelhado
     */
    static double[] flip(double[] x, int width, int height, boolean rgb) {
        int c = rgb ? 3 : 1;
        double[] out = new double[x.length];
        for (int y = 0; y < height; y++) {
            for (int i = 0; i < width; i++) {
                int de = (y * width + i) * c;
                int para = (y * width + (width - 1 - i)) * c;
                System.arraycopy(x, de, out, para, c);
            }
        }
        return out;
    }

    /**
     * Gera a versao espelhada de um conjunto, relendo e invertendo cada imagem.
     *
     * <p>Espelhar o vetor so funcionaria na representacao de pixels; com HOG as
     * caracteristicas precisam ser extraidas da imagem ja invertida. Reler custa
     * alguns segundos e vale a correcao.
     *
     * @param amostras amostras de origem
     * @param modo representacao usada
     * @return novas amostras espelhadas, com o mesmo rotulo
     */
    static List<Sample> espelhar(List<Sample> amostras, Entrada modo) {
        return amostras.parallelStream().map(s -> {
            try {
                return new Sample(extrair(s.origem(), modo, true), s.label(), s.origem(), true);
            } catch (Exception ex) {
                return null;
            }
        }).filter(s -> s != null).toList();
    }

    /**
     * Lista os arquivos de imagem de um diretorio, em ordem alfabetica.
     *
     * @param dir diretorio da classe
     * @return caminhos das imagens suportadas
     * @throws IOException se o diretorio nao puder ser percorrido
     */
    static List<Path> listarImagens(Path dir) throws IOException {
        try (Stream<Path> s = Files.walk(dir)) {
            return s.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().toLowerCase(Locale.ROOT)
                            .matches(".*\\.(png|jpg|jpeg|bmp|gif)"))
                    .sorted()
                    .toList();
        }
    }

    /**
     * Carrega um dataset organizado em subpastas, uma por classe.
     *
     * <p>As classes sao ordenadas pelo nome da pasta. Quando {@code maxPorClasse}
     * e positivo, sorteia esse numero de imagens por classe com a semente
     * informada, o que equilibra a base e mantem a selecao reproduzivel.
     * Arquivos que o decodificador nao consegue ler sao ignorados com aviso.
     *
     * @param root diretorio raiz do dataset
     * @param modo representacao usada no vetor de entrada
     * @param maxPorClasse limite de imagens por classe, ou 0 para usar todas
     * @param seed semente do sorteio
     * @return amostras rotuladas e nomes das classes
     * @throws Exception se o dataset for invalido ou inacessivel
     */
    static Dataset load(Path root, Entrada modo, int maxPorClasse, long seed) throws Exception {
        List<Path> dirs;
        try (Stream<Path> s = Files.list(root)) {
            dirs = s.filter(Files::isDirectory).sorted().toList();
        }
        List<String> classes = new ArrayList<>();
        List<Sample> samples = new ArrayList<>();
        for (Path dir : dirs) {
            int label = classes.size();
            List<Path> arquivos = new ArrayList<>(listarImagens(dir));
            int disponiveis = arquivos.size();
            if (maxPorClasse > 0 && arquivos.size() > maxPorClasse) {
                Collections.shuffle(arquivos, new Random(seed + label));
                arquivos = new ArrayList<>(arquivos.subList(0, maxPorClasse));
                Collections.sort(arquivos);
            }
            // Leitura paralela: o gargalo e a decodificacao JPEG.
            List<Sample> carregadas = arquivos.parallelStream().map(p -> {
                try {
                    return new Sample(extrair(p, modo, false), label, p, false);
                } catch (Exception ex) {
                    System.err.println("Ignorada: " + p + " | " + ex.getMessage());
                    return null;
                }
            }).filter(s -> s != null).toList();
            if (carregadas.isEmpty()) {
                throw new IllegalArgumentException("Classe sem imagens validas: " + dir);
            }
            samples.addAll(carregadas);
            classes.add(dir.getFileName().toString());
            System.out.printf("Classe %d: %-12s | disponiveis: %5d | usadas: %5d%n",
                    label, classes.get(label), disponiveis, carregadas.size());
        }
        if (classes.size() < 2) {
            throw new IllegalArgumentException("Crie ao menos duas pastas de classes");
        }
        return new Dataset(samples, classes);
    }

    /**
     * Divide a base de forma estratificada em treino, validacao e teste.
     *
     * <p>O sorteio ocorre dentro de cada classe, de modo que a proporcao entre
     * classes se mantem nos tres conjuntos. Como cada imagem pertence a um unico
     * conjunto, nao ha vazamento de dados; o aumento de dados e aplicado somente
     * depois da divisao, apenas sobre o treino.
     *
     * @param data base carregada
     * @param nClasses numero de classes
     * @param pTreino proporcao de treino
     * @param pValidacao proporcao de validacao
     * @param seed semente da divisao
     * @return os tres conjuntos
     */
    static Split dividir(Dataset data, int nClasses, double pTreino, double pValidacao, long seed) {
        List<Sample> treino = new ArrayList<>(), validacao = new ArrayList<>(), teste = new ArrayList<>();
        Random r = new Random(seed);
        for (int c = 0; c < nClasses; c++) {
            List<Sample> grupo = new ArrayList<>();
            for (Sample s : data.samples()) {
                if (s.label() == c) {
                    grupo.add(s);
                }
            }
            Collections.shuffle(grupo, r);
            int n = grupo.size();
            int nTreino = (int) Math.round(n * pTreino);
            int nValidacao = (int) Math.round(n * pValidacao);
            nTreino = Math.min(nTreino, n);
            nValidacao = Math.min(nValidacao, n - nTreino);
            treino.addAll(grupo.subList(0, nTreino));
            validacao.addAll(grupo.subList(nTreino, nTreino + nValidacao));
            teste.addAll(grupo.subList(nTreino + nValidacao, n));
        }
        return new Split(treino, validacao, teste);
    }

    /**
     * Estima media e desvio padrao de cada entrada usando SOMENTE o treino.
     * Estimar no conjunto completo causaria vazamento de informacao do teste.
     *
     * @param treino conjunto de treinamento
     * @return padronizador ajustado
     */
    static Normalizer ajustarNormalizador(List<Sample> treino) {
        int d = treino.get(0).x().length;
        double[] mean = new double[d], std = new double[d];
        for (Sample s : treino) {
            double[] x = s.x();
            for (int i = 0; i < d; i++) {
                mean[i] += x[i];
            }
        }
        for (int i = 0; i < d; i++) {
            mean[i] /= treino.size();
        }
        for (Sample s : treino) {
            double[] x = s.x();
            for (int i = 0; i < d; i++) {
                double dv = x[i] - mean[i];
                std[i] += dv * dv;
            }
        }
        for (int i = 0; i < d; i++) {
            std[i] = Math.max(1e-8, Math.sqrt(std[i] / treino.size()));
        }
        return new Normalizer(mean, std);
    }

    /**
     * Aplica a padronizacao, no lugar, a todas as amostras informadas.
     *
     * @param norm padronizador ajustado no treino
     * @param conjuntos conjuntos a transformar
     */
    @SafeVarargs
    static void normalizar(Normalizer norm, List<Sample>... conjuntos) {
        for (List<Sample> c : conjuntos) {
            c.parallelStream().forEach(s -> norm.apply(s.x()));
        }
    }

    /**
     * Gera o espelhamento horizontal de cada amostra de treino e o acrescenta ao
     * conjunto. Dobra o numero de exemplos sem coletar novas imagens.
     *
     * @param treino conjunto de treinamento, modificado
     * @param width largura das imagens
     * @param height altura das imagens
     * @param rgb modo de cor
     */
    static void aumentar(List<Sample> treino, int width, int height, boolean rgb) {
        List<Sample> extras = new ArrayList<>(treino.size());
        for (Sample s : treino) {
            extras.add(new Sample(flip(s.x(), width, height, rgb), s.label(), s.origem(), true));
        }
        treino.addAll(extras);
    }

    /**
     * Copia uma amostra com um vetor novo, para que a padronizacao de um
     * experimento nao altere os dados usados por outro.
     *
     * @param s amostra de origem
     * @return copia independente
     */
    static Sample copia(Sample s) {
        return new Sample(s.x().clone(), s.label(), s.origem(), s.espelhada());
    }

    // =====================================================================
    // 7. RELATORIOS GRAFICOS
    // =====================================================================

    /**
     * Desenha um texto centralizado horizontalmente em relacao a x.
     *
     * @param g contexto grafico
     * @param s texto
     * @param x coordenada horizontal do centro
     * @param y coordenada vertical da linha de base
     */
    static void centered(Graphics2D g, String s, int x, int y) {
        g.drawString(s, x - g.getFontMetrics().stringWidth(s) / 2, y);
    }

    /**
     * Cria uma imagem branca ja configurada para desenho suavizado.
     *
     * @param width largura
     * @param height altura
     * @return par imagem/contexto pronto para uso
     */
    static BufferedImage novaImagem(int width, int height) {
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, width, height);
        g.dispose();
        return img;
    }

    /** Cor padrao do texto dos relatorios. */
    static final Color TINTA = new Color(23, 36, 61);
    /** Azul usado em acertos e series de treino. */
    static final Color AZUL = new Color(35, 105, 180);
    /** Vermelho usado em erros e series de validacao. */
    static final Color VERMELHO = new Color(180, 75, 55);
    /** Verde usado na serie de acuracia. */
    static final Color VERDE = new Color(30, 140, 80);

    /**
     * Constroi um relatorio grafico com indicadores, matriz de confusao (contagem
     * e percentual por classe real) e tabela por classe.
     *
     * @param title identificacao do conjunto avaliado
     * @param m metricas calculadas
     * @param names nomes das classes
     * @return imagem RGB pronta para exportacao PNG
     */
    static BufferedImage reportImage(String title, Metrics m, List<String> names) {
        int n = names.size();
        BufferedImage probe = new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB);
        Graphics2D pg = probe.createGraphics();
        pg.setFont(new Font("SansSerif", Font.PLAIN, 15));
        int label = names.stream().mapToInt(s -> pg.getFontMetrics().stringWidth(s)).max().orElse(0);
        pg.dispose();
        int cell = Math.max(88, label + 16), left = Math.max(165, label + 35), top = 235;
        int width = Math.max(1100, left + n * cell + 40);
        int tableY = top + n * cell + 70, height = tableY + 34 * (n + 4) + 100;
        BufferedImage img = novaImagem(width, height);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.BOLD, 28));
        g.drawString("MLP | Avaliacao - " + title, 30, 45);
        g.setFont(new Font("SansSerif", Font.PLAIN, 16));
        g.drawString("Amostras: " + m.total + "   |   Acertos: " + m.correct
                + "   |   Erros: " + (m.total - m.correct), 30, 77);
        String[] labels = {"Acuracia", "Balanceada", "Precision macro", "Recall macro", "F1 macro"};
        double[] values = {m.accuracy, m.balancedAccuracy, m.macroPrecision, m.macroRecall, m.macroF1};
        int cw = (width - 70) / 5;
        for (int i = 0; i < 5; i++) {
            int x = 30 + i * cw;
            g.setColor(new Color(235, 242, 249));
            g.fillRoundRect(x, 94, cw - 10, 78, 12, 12);
            g.setColor(TINTA);
            g.setFont(new Font("SansSerif", Font.PLAIN, 15));
            centered(g, labels[i], x + (cw - 10) / 2, 118);
            g.setFont(new Font("SansSerif", Font.BOLD, 25));
            centered(g, pct(values[i]), x + (cw - 10) / 2, 151);
        }
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.BOLD, 19));
        g.drawString("Matriz de confusao | contagem e % da classe real", 30, 205);
        g.setFont(new Font("SansSerif", Font.PLAIN, 15));
        centered(g, "Previsto", left + n * cell / 2, 205);
        g.drawString("Real", 30, top - 10);
        for (int i = 0; i < n; i++) {
            g.setColor(TINTA);
            centered(g, names.get(i), left + i * cell + cell / 2, top - 7);
            g.drawString(names.get(i),
                    left - 12 - g.getFontMetrics().stringWidth(names.get(i)), top + i * cell + cell / 2 + 5);
            for (int j = 0; j < n; j++) {
                // Intensidade proporcional ao percentual da linha: comparavel entre classes.
                double t = m.normalized[i][j];
                Color base = i == j ? AZUL : VERMELHO;
                g.setColor(new Color(
                        (int) (250 + (base.getRed() - 250) * t),
                        (int) (250 + (base.getGreen() - 250) * t),
                        (int) (250 + (base.getBlue() - 250) * t)));
                int x = left + j * cell, y = top + i * cell;
                g.fillRect(x, y, cell - 2, cell - 2);
                g.setColor(t > 0.6 ? Color.WHITE : TINTA);
                g.setFont(new Font("SansSerif", Font.BOLD, 19));
                centered(g, Long.toString(m.matrix[i][j]), x + cell / 2, y + cell / 2);
                g.setFont(new Font("SansSerif", Font.PLAIN, 13));
                centered(g, String.format(Locale.ROOT, "%.1f%%", 100 * t), x + cell / 2, y + cell / 2 + 18);
            }
        }
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.PLAIN, 15));
        g.drawString("Azul: acertos | Vermelho: erros | Intensidade = % da classe real",
                30, tableY - 38);
        int first = Math.max(250, label + 55), step = (width - first - 30) / 5;
        String[] heads = {"Precision", "Recall", "F1-score", "Especificidade", "Suporte"};
        g.setFont(new Font("SansSerif", Font.BOLD, 16));
        g.drawString("Classe", 35, tableY);
        for (int j = 0; j < heads.length; j++) {
            centered(g, heads[j], first + step * j + step / 2, tableY);
        }
        for (int i = 0; i < n + 2; i++) {
            int y = tableY + 34 * (i + 1);
            g.setColor(i % 2 == 0 ? new Color(240, 244, 248) : Color.WHITE);
            g.fillRect(30, y - 23, width - 60, 33);
            g.setColor(TINTA);
            g.setFont(new Font("SansSerif", Font.PLAIN, 15));
            boolean cls = i < n;
            g.drawString(cls ? names.get(i) : i == n ? "Media macro" : "Media ponderada", 35, y);
            double[] v = cls
                    ? new double[] {m.precision[i], m.recall[i], m.f1[i], m.specificity[i]}
                    : i == n
                        ? new double[] {m.macroPrecision, m.macroRecall, m.macroF1, m.macroSpecificity}
                        : new double[] {m.weightedPrecision, m.weightedRecall, m.weightedF1, Double.NaN};
            for (int j = 0; j < 4; j++) {
                centered(g, m.total == 0 ? "N/D" : pct(v[j]), first + step * j + step / 2, y);
            }
            centered(g, Long.toString(cls ? m.support[i] : m.total), first + step * 4 + step / 2, y);
        }
        int foot = tableY + 34 * (n + 3);
        g.setColor(TINTA);
        g.drawString("Divisao por zero por classe = 0. Balanceada = recall medio das classes com suporte real.",
                30, foot);
        long[] pior = m.maiorConfusao();
        if (pior != null) {
            g.drawString("Par mais confundido: " + names.get((int) pior[0]) + " -> "
                    + names.get((int) pior[1]) + " (" + pior[2] + " casos)", 30, foot + 24);
        }
        g.dispose();
        return img;
    }

    /**
     * Desenha a curva de aprendizagem: perda de treino e de validacao no eixo
     * esquerdo e acuracia de validacao no eixo direito.
     *
     * @param titulo identificacao do experimento
     * @param logs registros de cada epoca
     * @return imagem do grafico
     */
    static BufferedImage curvaImagem(String titulo, List<EpochLog> logs) {
        int width = 1000, height = 520;
        BufferedImage img = novaImagem(width, height);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.BOLD, 22));
        g.drawString("Curva de aprendizagem - " + titulo, 30, 36);
        int left = 75, top = 60, W = width - left - 85, H = height - top - 95;
        double maxPerda = 1e-9;
        for (EpochLog e : logs) {
            maxPerda = Math.max(maxPerda, Math.max(e.perdaTreino(),
                    Double.isNaN(e.perdaValidacao()) ? 0 : e.perdaValidacao()));
        }
        final double escalaPerda = maxPerda * 1.1;
        maxPerda = escalaPerda;
        g.setFont(new Font("SansSerif", Font.PLAIN, 12));
        g.setColor(new Color(225, 230, 236));
        for (int t = 0; t <= 5; t++) {
            int y = top + H - t * H / 5;
            g.drawLine(left, y, left + W, y);
        }
        g.setColor(TINTA);
        for (int t = 0; t <= 5; t++) {
            int y = top + H - t * H / 5;
            g.drawString(String.format(Locale.ROOT, "%.3f", maxPerda * t / 5), 20, y + 4);
            g.drawString(String.format(Locale.ROOT, "%d%%", 20 * t), left + W + 10, y + 4);
        }
        g.drawLine(left, top, left, top + H);
        g.drawLine(left, top + H, left + W, top + H);
        int n = logs.size();
        desenharSerie(g, logs, n, left, top, W, H, AZUL, e -> e.perdaTreino() / escalaPerda);
        desenharSerie(g, logs, n, left, top, W, H, VERMELHO,
                e -> Double.isNaN(e.perdaValidacao()) ? Double.NaN : e.perdaValidacao() / escalaPerda);
        desenharSerie(g, logs, n, left, top, W, H, VERDE, EpochLog::acuraciaValidacao);
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.PLAIN, 13));
        g.drawString("Epoca 1", left, top + H + 20);
        g.drawString("Epoca " + n, left + W - 55, top + H + 20);
        g.drawString("Perda", 20, top - 12);
        g.drawString("Acuracia", left + W + 10, top - 12);
        int ly = height - 48;
        legenda(g, AZUL, "Perda treino", 30, ly);
        legenda(g, VERMELHO, "Perda validacao", 190, ly);
        legenda(g, VERDE, "Acuracia validacao", 380, ly);
        EpochLog ultimo = logs.get(n - 1);
        g.setColor(TINTA);
        g.drawString(String.format(Locale.ROOT,
                "Final: perda treino %.4f | perda val %.4f | acc val %s | F1 val %s | %.1f s",
                ultimo.perdaTreino(), ultimo.perdaValidacao(), pct(ultimo.acuraciaValidacao()),
                pct(ultimo.f1Validacao()), ultimo.segundos()), 30, height - 20);
        g.dispose();
        return img;
    }

    /** Interface funcional usada para extrair a serie plotada de cada epoca. */
    interface Serie {
        double valor(EpochLog e);
    }

    /**
     * Desenha uma serie normalizada em [0,1] sobre a area do grafico.
     *
     * @param g contexto grafico
     * @param logs registros
     * @param n quantidade de pontos
     * @param left margem esquerda
     * @param top margem superior
     * @param W largura util
     * @param H altura util
     * @param cor cor da linha
     * @param f extrator do valor normalizado
     */
    static void desenharSerie(Graphics2D g, List<EpochLog> logs, int n, int left, int top,
                              int W, int H, Color cor, Serie f) {
        g.setColor(cor);
        g.setStroke(new BasicStroke(2f));
        int px = 0, py = 0;
        boolean primeiro = true;
        for (int i = 0; i < n; i++) {
            double v = f.valor(logs.get(i));
            if (Double.isNaN(v)) {
                continue;
            }
            int x = left + (n == 1 ? 0 : i * W / (n - 1));
            int y = top + H - (int) (Math.min(1, Math.max(0, v)) * H);
            if (!primeiro) {
                g.drawLine(px, py, x, y);
            } else {
                g.fillOval(x - 3, y - 3, 6, 6);
            }
            px = x;
            py = y;
            primeiro = false;
        }
        g.setStroke(new BasicStroke(1f));
    }

    /**
     * Desenha um item de legenda.
     *
     * @param g contexto grafico
     * @param cor cor do marcador
     * @param texto rotulo
     * @param x posicao horizontal
     * @param y posicao vertical
     */
    static void legenda(Graphics2D g, Color cor, String texto, int x, int y) {
        g.setColor(cor);
        g.fillRect(x, y - 10, 22, 6);
        g.setColor(TINTA);
        g.drawString(texto, x + 28, y - 4);
    }

    /**
     * Monta a tabela comparativa dos experimentos.
     *
     * @param resultados resultados de cada configuracao
     * @param entradas numero de entradas da rede
     * @param saidas numero de classes
     * @param melhor indice da configuracao escolhida
     * @return imagem da tabela
     */
    /**
     * Classifica uma versao comparando-a com a melhor versao anterior da
     * sequencia, pelo F1 macro de validacao.
     *
     * <p>E este criterio, e nao a impressao de quem escreve, que decide se uma
     * ideia entrou ou saiu do projeto.
     *
     * @param resultados sequencia completa, na ordem em que foi executada
     * @param i indice da versao avaliada
     * @return "ponto de partida", "aprovada" ou "descartada"
     */
    static String veredito(List<Result> resultados, int i) {
        if (i == 0) {
            return "ponto de partida";
        }
        double melhorAnterior = Double.NEGATIVE_INFINITY;
        for (int j = 0; j < i; j++) {
            melhorAnterior = Math.max(melhorAnterior, resultados.get(j).validacao().macroF1);
        }
        double atual = resultados.get(i).validacao().macroF1;
        return atual > melhorAnterior ? "aprovada" : "descartada";
    }

    /**
     * Desenha a evolucao do projeto: uma barra por versao, com o F1 macro de
     * validacao e a nota do que mudou.
     *
     * <p>Versoes aprovadas sao desenhadas em verde, descartadas em vermelho; a
     * versao escolhida recebe contorno. E a figura que resume, em uma imagem
     * so, o caminho percorrido ate o modelo final.
     *
     * @param resultados sequencia completa de versoes
     * @param melhor indice da versao escolhida
     * @return imagem pronta para ser salva
     */
    static BufferedImage evolucaoImagem(List<Result> resultados, int melhor) {
        int linha = 86, topo = 120, esq = 300, larguraBarra = 760;
        int width = esq + larguraBarra + 160;
        int height = topo + linha * resultados.size() + 70;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, width, height);
        g.setColor(new Color(25, 32, 45));
        g.setFont(new Font("SansSerif", Font.BOLD, 24));
        g.drawString("Evolucao do projeto - F1 macro em validacao", 30, 48);
        g.setFont(new Font("SansSerif", Font.PLAIN, 14));
        g.setColor(new Color(90, 100, 115));
        g.drawString("Verde: a mudanca melhorou o melhor resultado ate entao. "
                + "Vermelho: a mudanca foi descartada.", 30, 76);

        double maximo = 0;
        for (Result r : resultados) {
            maximo = Math.max(maximo, r.validacao().macroF1);
        }
        double escala = Math.max(0.1, maximo * 1.25);
        // Linhas-guia a cada 10 pontos percentuais.
        g.setFont(new Font("SansSerif", Font.PLAIN, 12));
        for (double v = 0; v <= escala; v += 0.10) {
            int x = esq + (int) (larguraBarra * v / escala);
            g.setColor(new Color(232, 236, 242));
            g.drawLine(x, topo - 14, x, topo + linha * resultados.size() - 18);
            g.setColor(new Color(140, 148, 162));
            g.drawString(String.format(Locale.ROOT, "%.0f%%", v * 100), x - 10, topo - 20);
        }
        for (int i = 0; i < resultados.size(); i++) {
            Result r = resultados.get(i);
            int y = topo + i * linha;
            String ver = veredito(resultados, i);
            Color cor = switch (ver) {
                case "aprovada" -> new Color(46, 150, 90);
                case "descartada" -> new Color(205, 76, 70);
                default -> new Color(110, 122, 140);
            };
            g.setColor(new Color(25, 32, 45));
            g.setFont(new Font("SansSerif", Font.BOLD, 14));
            g.drawString(r.cfg().nome(), 30, y + 14);
            g.setColor(new Color(105, 115, 130));
            g.setFont(new Font("SansSerif", Font.PLAIN, 11));
            // Tres linhas cobrem a nota mais longa da sequencia.
            for (int k = 0; k < 3; k++) {
                g.drawString(quebrar(r.cfg().nota(), 46, k), 30, y + 31 + k * 14);
            }

            int larg = Math.max(2, (int) (larguraBarra * r.validacao().macroF1 / escala));
            g.setColor(cor);
            g.fillRect(esq, y, larg, 26);
            if (i == melhor) {
                g.setColor(new Color(25, 32, 45));
                g.drawRect(esq - 2, y - 2, larg + 4, 30);
            }
            g.setColor(new Color(25, 32, 45));
            g.setFont(new Font("SansSerif", Font.BOLD, 14));
            g.drawString(pct(r.validacao().macroF1) + (i == melhor ? "  (escolhida)" : ""),
                    esq + larg + 10, y + 19);
            g.setColor(cor);
            g.setFont(new Font("SansSerif", Font.PLAIN, 12));
            g.drawString(ver, esq, y + 46);
        }
        g.dispose();
        return img;
    }

    /**
     * Devolve a enesima linha de um texto quebrado em larguras aproximadas.
     *
     * @param texto texto completo
     * @param largura numero alvo de caracteres por linha
     * @param indice linha desejada, a partir de 0
     * @return a linha pedida, ou vazio se ela nao existir
     */
    static String quebrar(String texto, int largura, int indice) {
        List<String> linhas = new ArrayList<>();
        StringBuilder atual = new StringBuilder();
        for (String palavra : texto.split(" ")) {
            if (atual.length() + palavra.length() + 1 > largura && atual.length() > 0) {
                linhas.add(atual.toString());
                atual.setLength(0);
            }
            if (atual.length() > 0) {
                atual.append(' ');
            }
            atual.append(palavra);
        }
        if (atual.length() > 0) {
            linhas.add(atual.toString());
        }
        return indice < linhas.size() ? linhas.get(indice) : "";
    }

    static BufferedImage comparativoImagem(List<Result> resultados, int saidas, int melhor) {
        int width = 1460, height = 165 + 40 * (resultados.size() + 1);
        BufferedImage img = novaImagem(width, height);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.BOLD, 24));
        g.drawString("Comparacao dos experimentos | metricas no conjunto de VALIDACAO", 30, 42);
        g.setFont(new Font("SansSerif", Font.PLAIN, 14));
        g.drawString("Mesma divisao de dados e mesma semente em todas as configuracoes. "
                + "Selecao pelo maior F1-score macro de validacao.", 30, 68);
        String[] heads = {"Versao", "Entrada", "Arquitetura", "Taxa", "Drop.",
            "Aum.", "Melhor", "Tempo (s)", "Acuracia", "F1 macro", "Veredito"};
        int[] xs = {35, 265, 430, 700, 775, 840, 900, 975, 1080, 1185, 1290};
        int y0 = 110;
        g.setFont(new Font("SansSerif", Font.BOLD, 15));
        for (int i = 0; i < heads.length; i++) {
            g.drawString(heads[i], xs[i], y0);
        }
        for (int i = 0; i < resultados.size(); i++) {
            Result r = resultados.get(i);
            int y = y0 + 40 * (i + 1);
            g.setColor(i == melhor ? new Color(224, 240, 228) : (i % 2 == 0 ? new Color(242, 245, 249) : Color.WHITE));
            g.fillRect(30, y - 24, width - 60, 36);
            g.setColor(TINTA);
            g.setFont(new Font("SansSerif", i == melhor ? Font.BOLD : Font.PLAIN, 15));
            String[] vals = {
                (i == melhor ? "> " : "") + r.cfg().nome(),
                r.cfg().entrada().descricao(),
                r.cfg().arquitetura(r.cfg().entrada().dimensao(), saidas),
                String.format(Locale.ROOT, "%.4f", r.cfg().taxa()),
                r.cfg().dropout() > 0 ? String.format(Locale.ROOT, "%.0f%%",
                        100 * r.cfg().dropout()) : "-",
                r.cfg().aumento() ? "sim" : "nao",
                r.net().melhorEpoca > 0 ? Integer.toString(r.net().melhorEpoca) : "-",
                String.format(Locale.ROOT, "%.1f", r.segundos()),
                pct(r.validacao().accuracy),
                pct(r.validacao().macroF1),
                veredito(resultados, i)
            };
            for (int j = 0; j < vals.length; j++) {
                g.drawString(vals[j], xs[j], y);
            }
        }
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.PLAIN, 13));
        g.drawString("A linha destacada com \">\" e a configuracao selecionada pela validacao. "
                + "\"Melhor\" = epoca cujos pesos foram restaurados pela parada antecipada.",
                35, y0 + 40 * (resultados.size() + 1) + 4);
        g.dispose();
        return img;
    }

    /**
     * Monta a folha de demonstracao com miniaturas, classe real, classe prevista
     * e confianca do modelo.
     *
     * @param itens amostras selecionadas do conjunto de teste
     * @param previsoes previsoes correspondentes
     * @param classes nomes das classes
     * @return imagem da folha de demonstracao
     */
    static BufferedImage predicoesImagem(List<Sample> itens, List<Prediction> previsoes,
                                         List<String> classes) {
        int colunas = 4, thumb = 150, pad = 22;
        int linhas = (itens.size() + colunas - 1) / colunas;
        int celulaH = thumb + 92;
        int width = pad + colunas * (thumb + pad), height = 92 + linhas * celulaH;
        BufferedImage img = novaImagem(Math.max(900, width), height);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,
                RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,
                RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.setColor(TINTA);
        g.setFont(new Font("SansSerif", Font.BOLD, 24));
        g.drawString("Demonstracao | predicoes do conjunto de TESTE", 25, 40);
        g.setFont(new Font("SansSerif", Font.PLAIN, 14));
        g.drawString("Verde: acerto | Vermelho: erro. A confianca e a probabilidade softmax da classe prevista.",
                25, 64);
        for (int i = 0; i < itens.size(); i++) {
            int c = i % colunas, l = i / colunas;
            int x = pad + c * (thumb + pad), y = 92 + l * celulaH;
            Sample s = itens.get(i);
            Prediction p = previsoes.get(i);
            boolean acerto = p.classe() == s.label();
            g.setColor(acerto ? VERDE : VERMELHO);
            g.fillRect(x - 3, y - 3, thumb + 6, thumb + 6);
            try {
                BufferedImage src = ImageIO.read(s.origem().toFile());
                if (src != null) {
                    g.drawImage(src, x, y, thumb, thumb, null);
                }
            } catch (Exception ex) {
                g.setColor(Color.LIGHT_GRAY);
                g.fillRect(x, y, thumb, thumb);
            }
            g.setColor(TINTA);
            g.setFont(new Font("SansSerif", Font.PLAIN, 13));
            g.drawString("Real:     " + classes.get(s.label()), x, y + thumb + 20);
            g.setFont(new Font("SansSerif", Font.BOLD, 13));
            g.setColor(acerto ? VERDE : VERMELHO);
            g.drawString("Previsto: " + classes.get(p.classe()), x, y + thumb + 38);
            g.setColor(TINTA);
            g.setFont(new Font("SansSerif", Font.PLAIN, 13));
            g.drawString(String.format(Locale.ROOT, "Confianca: %.1f%%", 100 * p.confianca()),
                    x, y + thumb + 56);
            String arquivo = s.origem().getFileName().toString();
            if (arquivo.length() > 22) {
                arquivo = arquivo.substring(0, 20) + "...";
            }
            g.setFont(new Font("SansSerif", Font.PLAIN, 11));
            g.setColor(Color.GRAY);
            g.drawString(arquivo, x, y + thumb + 74);
        }
        g.dispose();
        return img;
    }

    /**
     * Grava uma imagem como PNG e informa o caminho absoluto no terminal.
     *
     * @param image imagem a salvar
     * @param path destino do arquivo
     * @throws IOException se a gravacao falhar
     */
    static void saveReport(BufferedImage image, Path path) throws IOException {
        Path pai = path.toAbsolutePath().getParent();
        if (pai != null) {
            Files.createDirectories(pai);
        }
        if (!ImageIO.write(image, "png", path.toFile())) {
            throw new IOException("Codificador PNG indisponivel");
        }
        System.out.println("Gravado: " + path.toAbsolutePath());
    }

    // =====================================================================
    // 8. INTERFACE GRAFICA OPCIONAL
    // =====================================================================

    /**
     * Abre a interface Swing com arquitetura, curva de perda e relatorios.
     * A interface e criada na Event Dispatch Thread e omitida em modo headless.
     *
     * @param abas pares titulo/imagem a exibir
     */
    void visualize(Map<String, BufferedImage> abas) {
        if (GraphicsEnvironment.isHeadless()) {
            System.out.println("Sem ambiente grafico; visualizacao Swing omitida.");
            return;
        }
        List<Double> errors = List.copyOf(history);
        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame("MLP - Arquitetura e erro");
            frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
            JTabbedPane tabs = new JTabbedPane();
            tabs.addTab("Arquitetura", new JPanel() {
                /** Desenha as camadas, os neuronios e as conexoes da arquitetura. */
                @Override
                protected void paintComponent(Graphics gg) {
                    super.paintComponent(gg);
                    Graphics2D g = (Graphics2D) gg.create();
                    g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                            RenderingHints.VALUE_ANTIALIAS_ON);
                    int L = sizes.length;
                    int[][] ys = new int[L][];
                    int[] xs = new int[L];
                    for (int l = 0; l < L; l++) {
                        xs[l] = 60 + l * (getWidth() - 120) / (L - 1);
                        int n = Math.min(12, sizes[l]);
                        ys[l] = new int[n];
                        for (int j = 0; j < n; j++) {
                            ys[l][j] = 65 + (j + 1) * (getHeight() - 140) / (n + 1);
                        }
                    }
                    g.setColor(new Color(190, 200, 210));
                    for (int l = 1; l < L; l++) {
                        for (int y : ys[l - 1]) {
                            for (int yy : ys[l]) {
                                g.drawLine(xs[l - 1], y, xs[l], yy);
                            }
                        }
                    }
                    for (int l = 0; l < L; l++) {
                        g.setColor(Color.DARK_GRAY);
                        String title = (l == 0 ? "Entrada" : l == L - 1 ? "Saida" : "Oculta " + l)
                                + ": " + sizes[l];
                        g.drawString(title, xs[l] - g.getFontMetrics().stringWidth(title) / 2, 30);
                        for (int y : ys[l]) {
                            g.setColor(l == L - 1 ? VERDE : AZUL);
                            g.fillOval(xs[l] - 7, y - 7, 14, 14);
                        }
                        if (sizes[l] > 12) {
                            g.setColor(Color.DARK_GRAY);
                            g.drawString("...", xs[l] - 5, getHeight() - 35);
                        }
                    }
                    g.dispose();
                }
            });
            tabs.addTab("Erro por epoca", new JPanel() {
                /** Desenha a curva da perda media por epoca de treinamento. */
                @Override
                protected void paintComponent(Graphics gg) {
                    super.paintComponent(gg);
                    Graphics2D g = (Graphics2D) gg.create();
                    g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,
                            RenderingHints.VALUE_ANTIALIAS_ON);
                    int left = 75, top = 35, W = Math.max(1, getWidth() - 105),
                            H = Math.max(1, getHeight() - 95);
                    double max = Math.max(1e-12,
                            errors.stream().mapToDouble(Double::doubleValue).max().orElse(1));
                    g.setColor(Color.DARK_GRAY);
                    g.drawLine(left, top, left, top + H);
                    g.drawLine(left, top + H, left + W, top + H);
                    for (int t = 0; t <= 5; t++) {
                        int y = top + H - t * H / 5;
                        g.drawString(String.format(Locale.ROOT, "%.4f", max * t / 5), 5, y);
                    }
                    g.drawString("Epoca 1", left, top + H + 20);
                    g.drawString("Epoca " + errors.size(), left + W - 80, top + H + 20);
                    g.setColor(AZUL);
                    int px = left, py = top + H;
                    for (int i = 0; i < errors.size(); i++) {
                        int x = left + i * W / Math.max(1, errors.size() - 1);
                        int y = top + H - (int) (errors.get(i) / max * H);
                        if (i > 0) {
                            g.drawLine(px, py, x, y);
                        } else {
                            g.fillOval(x - 2, y - 2, 4, 4);
                        }
                        px = x;
                        py = y;
                    }
                    g.dispose();
                }
            });
            abas.forEach((titulo, imagem) ->
                    tabs.addTab(titulo, new JScrollPane(new JLabel(new ImageIcon(imagem)))));
            frame.add(tabs);
            frame.setSize(1100, 700);
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }

    // =====================================================================
    // 9. PERSISTENCIA DO MODELO
    // =====================================================================

    /**
     * Salva arquitetura, hiperparametros, pesos, biases, classes, parametros de
     * pre-processamento e a padronizacao aprendida no treino.
     *
     * @param path caminho do arquivo do modelo
     * @param classes nomes das classes
     * @param width largura das imagens
     * @param height altura das imagens
     * @param rgb indica se utiliza imagens coloridas
     * @param norm padronizacao usada, ou null
     * @throws IOException erro durante a gravacao
     */
    public void saveModel(Path path, List<String> classes, int width, int height,
                          boolean rgb, Normalizer norm, Entrada entrada) throws IOException {
        Path pai = path.toAbsolutePath().getParent();
        if (pai != null) {
            Files.createDirectories(pai);
        }
        try (DataOutputStream out = new DataOutputStream(
                new BufferedOutputStream(Files.newOutputStream(path)))) {
            out.writeUTF("MLP");
            out.writeInt(3);                 // versao do formato
            out.writeUTF(entrada.name());
            out.writeInt(width);
            out.writeInt(height);
            out.writeBoolean(rgb);
            out.writeInt(sizes.length);
            for (int size : sizes) {
                out.writeInt(size);
            }
            out.writeDouble(rate);
            out.writeUTF(hidden.name());
            out.writeUTF(output.name());
            out.writeInt(classes.size());
            for (String name : classes) {
                out.writeUTF(name);
            }
            out.writeBoolean(norm != null);
            if (norm != null) {
                out.writeInt(norm.mean().length);
                for (int i = 0; i < norm.mean().length; i++) {
                    out.writeDouble(norm.mean()[i]);
                    out.writeDouble(norm.std()[i]);
                }
            }
            for (int l = 1; l < sizes.length; l++) {
                for (int j = 0; j < sizes[l]; j++) {
                    out.writeDouble(b[l][j]);
                    for (int i = 0; i < sizes[l - 1]; i++) {
                        out.writeDouble(w[l][j][i]);
                    }
                }
            }
        }
        System.out.println("Modelo salvo em: " + path.toAbsolutePath());
    }

    /**
     * Recupera um modelo previamente treinado (formatos 1 e 2).
     *
     * @param path caminho do arquivo do modelo
     * @return modelo e configuracoes recuperadas
     * @throws IOException erro durante a leitura
     */
    public static SavedModel loadModel(Path path) throws IOException {
        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(path)))) {
            String magic = in.readUTF();
            int version = in.readInt();
            if (!magic.equals("MLP") || version < 1 || version > 3) {
                throw new IOException("Formato de modelo incompativel");
            }
            Entrada entrada = version >= 3 ? Entrada.valueOf(in.readUTF()) : Entrada.PIXELS;
            int width = in.readInt();
            int height = in.readInt();
            boolean rgb = in.readBoolean();
            int layers = in.readInt();
            int[] sizes = new int[layers];
            for (int l = 0; l < layers; l++) {
                sizes[l] = in.readInt();
            }
            double rate = in.readDouble();
            Activation hidden = Activation.valueOf(in.readUTF());
            Activation output = Activation.valueOf(in.readUTF());
            int totalClasses = in.readInt();
            List<String> classes = new ArrayList<>();
            for (int i = 0; i < totalClasses; i++) {
                classes.add(in.readUTF());
            }
            Normalizer norm = null;
            if (version >= 2 && in.readBoolean()) {
                int d = in.readInt();
                double[] mean = new double[d], std = new double[d];
                for (int i = 0; i < d; i++) {
                    mean[i] = in.readDouble();
                    std[i] = in.readDouble();
                }
                norm = new Normalizer(mean, std);
            }
            MLP net = new MLP(sizes, rate, hidden, output, SEMENTE);
            for (int l = 1; l < sizes.length; l++) {
                for (int j = 0; j < sizes[l]; j++) {
                    net.b[l][j] = in.readDouble();
                    for (int i = 0; i < sizes[l - 1]; i++) {
                        net.w[l][j][i] = in.readDouble();
                    }
                }
            }
            return new SavedModel(net, classes, width, height, rgb, norm, entrada);
        }
    }

    // =====================================================================
    // 10. COMANDOS DE LINHA DE COMANDO
    // =====================================================================

    /**
     * Sequencia de versoes avaliadas pelo comando {@code experiments}.
     *
     * <p>Cada entrada muda <strong>um</strong> fator em relacao a anterior, de
     * modo que a tabela comparativa funciona como um diario da evolucao do
     * projeto: algumas mudancas foram aprovadas, outras descartadas.
     *
     * @param epocas numero de epocas de cada versao
     * @return lista ordenada das versoes
     */
    static List<Config> configuracoes(int epocas) {
        return List.of(
            // V0 roda menos epocas de proposito: com lote 1 nao ha paralelismo e
            // cada epoca custa cerca de vinte vezes mais que as seguintes. O
            // custo por epoca e, ele proprio, um resultado do experimento.
            new Config("V0-sigmoide-erro-quadratico", new int[] {128, 64, 32}, 0.01,
                    Math.min(10, epocas), 1,
                    0.0, 0.0, 0.0, Activation.RELU, Activation.SIGMOID, false, 0,
                    Entrada.PIXELS,
                    "Ponto de partida: sigmoide na saida, erro quadratico, uma amostra por "
                    + "atualizacao, sem momento."),
            new Config("V1-softmax-minilote", new int[] {256, 128}, 0.01, epocas, 32, 0.9,
                    0.0, 0.02, Activation.RELU, Activation.SOFTMAX, false, 0, Entrada.PIXELS,
                    "Troca para softmax + entropia cruzada e minilotes de 32 com momento 0,9."),
            new Config("V2-taxa-alta", new int[] {256, 128}, 0.08, epocas, 32, 0.9,
                    0.0, 0.02, Activation.RELU, Activation.SOFTMAX, false, 0, Entrada.PIXELS,
                    "Tentativa de acelerar o treino multiplicando a taxa por 8."),
            new Config("V3-L2-aumento", new int[] {256, 128}, 0.01, epocas, 32, 0.9,
                    1e-5, 0.02, Activation.RELU, Activation.SOFTMAX, true, 0, Entrada.PIXELS,
                    "Primeiras medidas contra o sobreajuste: L2 e espelhamento horizontal."),
            new Config("V4-dropout-alto", new int[] {256, 128}, 0.01, epocas, 32, 0.9,
                    1e-5, 0.02, Activation.RELU, Activation.SOFTMAX, true, 0.6, Entrada.PIXELS,
                    "Dropout forte (60%) para tentar fechar a lacuna entre treino e validacao."),
            new Config("V5-hog-cor", new int[] {512, 256}, 0.01, epocas, 32, 0.9,
                    1e-5, 0.02, Activation.RELU, Activation.SOFTMAX, false, 0.2, Entrada.HOG,
                    "Troca a representacao: HOG + descritores de cor no lugar dos pixels crus."),
            new Config("V6-hog-cor-aumento", new int[] {512, 256}, 0.01, epocas, 32, 0.9,
                    1e-5, 0.02, Activation.RELU, Activation.SOFTMAX, true, 0.3, Entrada.HOG,
                    "Versao final: HOG + cor, dropout 30%, L2 e espelhamento.")
        );
    }

    /**
     * Le uma opcao inteira da linha de comando no formato --chave valor.
     *
     * @param args argumentos recebidos
     * @param chave nome da opcao
     * @param padrao valor usado quando a opcao nao aparece
     * @return valor lido ou o padrao
     */
    static int opcaoInt(String[] args, String chave, int padrao) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equalsIgnoreCase(chave)) {
                return Integer.parseInt(args[i + 1]);
            }
        }
        return padrao;
    }

    /**
     * Verifica a presenca de uma opcao booleana.
     *
     * @param args argumentos recebidos
     * @param chave nome da opcao
     * @return true se a opcao foi informada
     */
    static boolean temOpcao(String[] args, String chave) {
        return Arrays.stream(args).anyMatch(a -> a.equalsIgnoreCase(chave));
    }

    /**
     * Le uma opcao textual da linha de comando no formato --chave valor.
     *
     * @param args argumentos recebidos
     * @param chave nome da opcao
     * @param padrao valor usado quando a opcao nao aparece
     * @return valor lido ou o padrao
     */
    static String opcaoTexto(String[] args, String chave, String padrao) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equalsIgnoreCase(chave)) {
                return args[i + 1];
            }
        }
        return padrao;
    }

    /** Imprime as condicoes de execucao, necessarias para reproduzir os resultados. */
    static void ambiente() {
        System.out.println("Java " + System.getProperty("java.version")
                + " | " + System.getProperty("os.name")
                + " | nucleos disponiveis: " + THREADS
                + " | memoria maxima: " + (Runtime.getRuntime().maxMemory() >> 20) + " MB");
        System.out.println("Semente: " + SEMENTE + " | entrada: " + LARGURA + "x" + ALTURA
                + (RGB ? " RGB" : " cinza") + " | max por classe: " + MAX_POR_CLASSE
                + " | divisao: " + (int) (100 * P_TREINO) + "/" + (int) (100 * P_VALIDACAO)
                + "/" + (int) Math.round(100 * (1 - P_TREINO - P_VALIDACAO)));
    }

    /**
     * Comando {@code stats}: descreve a base sem treinar nada.
     *
     * @param root diretorio da base
     * @throws Exception se a base nao puder ser lida
     */
    static void stats(Path root) throws Exception {
        List<Path> dirs;
        try (Stream<Path> s = Files.list(root)) {
            dirs = s.filter(Files::isDirectory).sorted().toList();
        }
        Files.createDirectories(SAIDA);
        StringBuilder csv = new StringBuilder(
                "classe,imagens,jpg,jpeg,png,outros,largura_min,largura_mediana,largura_max,"
                + "altura_min,altura_mediana,altura_max\n");
        System.out.printf("%-14s %8s %22s %22s%n", "Classe", "Imagens", "Largura (min/med/max)",
                "Altura (min/med/max)");
        long total = 0;
        for (Path dir : dirs) {
            List<Path> arquivos = listarImagens(dir);
            total += arquivos.size();
            int[][] dims = arquivos.parallelStream().map(MLP::dimensoes)
                    .filter(d -> d != null).toArray(int[][]::new);
            int[] larguras = Arrays.stream(dims).mapToInt(d -> d[0]).sorted().toArray();
            int[] alturas = Arrays.stream(dims).mapToInt(d -> d[1]).sorted().toArray();
            Map<String, Long> ext = new LinkedHashMap<>();
            for (Path p : arquivos) {
                String nome = p.getFileName().toString().toLowerCase(Locale.ROOT);
                String e = nome.substring(nome.lastIndexOf('.') + 1);
                ext.merge(e, 1L, Long::sum);
            }
            String nome = dir.getFileName().toString();
            System.out.printf("%-14s %8d %22s %22s%n", nome, arquivos.size(),
                    larguras.length == 0 ? "-" : larguras[0] + " / " + larguras[larguras.length / 2]
                            + " / " + larguras[larguras.length - 1],
                    alturas.length == 0 ? "-" : alturas[0] + " / " + alturas[alturas.length / 2]
                            + " / " + alturas[alturas.length - 1]);
            csv.append(nome).append(',').append(arquivos.size()).append(',')
               .append(ext.getOrDefault("jpg", 0L)).append(',')
               .append(ext.getOrDefault("jpeg", 0L)).append(',')
               .append(ext.getOrDefault("png", 0L)).append(',')
               .append(arquivos.size() - ext.getOrDefault("jpg", 0L)
                       - ext.getOrDefault("jpeg", 0L) - ext.getOrDefault("png", 0L)).append(',');
            if (larguras.length == 0) {
                csv.append("0,0,0,0,0,0\n");
            } else {
                csv.append(larguras[0]).append(',').append(larguras[larguras.length / 2]).append(',')
                   .append(larguras[larguras.length - 1]).append(',')
                   .append(alturas[0]).append(',').append(alturas[alturas.length / 2]).append(',')
                   .append(alturas[alturas.length - 1]).append('\n');
            }
        }
        System.out.println("Total de imagens: " + total + " em " + dirs.size() + " classes");
        Path saida = SAIDA.resolve("base_estatisticas.csv");
        Files.writeString(saida, csv.toString());
        System.out.println("Gravado: " + saida.toAbsolutePath());
    }

    /**
     * Le largura e altura de uma imagem sem decodificar os pixels.
     *
     * @param p caminho do arquivo
     * @return vetor {largura, altura} ou null se o formato nao for reconhecido
     */
    static int[] dimensoes(Path p) {
        try (ImageInputStream in = ImageIO.createImageInputStream(p.toFile())) {
            Iterator<ImageReader> it = ImageIO.getImageReaders(in);
            if (!it.hasNext()) {
                return null;
            }
            ImageReader r = it.next();
            r.setInput(in);
            int[] d = {r.getWidth(0), r.getHeight(0)};
            r.dispose();
            return d;
        } catch (Exception ex) {
            return null;
        }
    }

    /**
     * Prepara a base: carrega, divide, aumenta (opcional) e padroniza.
     *
     * @param dataset diretorio da base
     * @param aumento true para espelhar o conjunto de treino
     * @return base, divisao e padronizador, nesta ordem, em um vetor de objetos
     * @throws Exception se a base nao puder ser lida
     */
    static Object[] preparar(Path dataset, boolean aumento) throws Exception {
        return preparar(dataset, Entrada.PIXELS, aumento, new LinkedHashMap<>());
    }

    /**
     * Prepara os dados para um experimento: carrega (ou reaproveita do cache),
     * divide, aumenta e padroniza.
     *
     * <p>As amostras sao sempre <em>copiadas</em> antes de padronizar, porque a
     * padronizacao altera o vetor no lugar e os dados brutos ficam no cache para
     * os experimentos seguintes.
     *
     * @param dataset diretorio da base
     * @param modo representacao de entrada
     * @param aumento true para acrescentar o espelhamento ao treino
     * @param cache mapa de bases brutas ja carregadas, por representacao
     * @return vetor {Dataset, Split, Normalizer}
     * @throws Exception se a base nao puder ser lida
     */
    static Object[] preparar(Path dataset, Entrada modo, boolean aumento,
                             Map<Entrada, Dataset> cache) throws Exception {
        Dataset data = cache.get(modo);
        if (data == null) {
            long t0 = System.nanoTime();
            data = load(dataset, modo, MAX_POR_CLASSE, SEMENTE);
            System.out.printf(Locale.ROOT,
                    "Representacao %s | %d componentes | %d imagens carregadas em %.1f s%n",
                    modo, modo.dimensao(), data.samples().size(),
                    (System.nanoTime() - t0) / 1e9);
            cache.put(modo, data);
        }
        Split split = dividir(data, data.classes().size(), P_TREINO, P_VALIDACAO, SEMENTE);
        List<Sample> treino = new ArrayList<>(split.treino().stream().map(MLP::copia).toList());
        List<Sample> validacao = new ArrayList<>(split.validacao().stream().map(MLP::copia).toList());
        List<Sample> teste = new ArrayList<>(split.teste().stream().map(MLP::copia).toList());
        if (aumento) {
            long t0 = System.nanoTime();
            treino.addAll(espelhar(split.treino(), modo));
            System.out.printf(Locale.ROOT,
                    "Aumento de dados: espelhamento horizontal | treino = %d (%.1f s)%n",
                    treino.size(), (System.nanoTime() - t0) / 1e9);
        }
        Normalizer norm = ajustarNormalizador(treino);
        normalizar(norm, treino, validacao, teste);
        System.out.printf("Treino: %d | Validacao: %d | Teste: %d%n",
                treino.size(), validacao.size(), teste.size());
        return new Object[] {data, new Split(treino, validacao, teste), norm};
    }

    /**
     * Treina uma configuracao e devolve o resultado de validacao.
     *
     * @param cfg configuracao
     * @param treino conjunto de treinamento
     * @param validacao conjunto de validacao
     * @param classes nomes das classes
     * @param entradas numero de entradas
     * @return resultado do experimento
     */
    static Result treinar(Config cfg, List<Sample> treino, List<Sample> validacao,
                          List<String> classes, int entradas) {
        int saidas = classes.size();
        int[] arquitetura = new int[cfg.ocultas().length + 2];
        arquitetura[0] = entradas;
        System.arraycopy(cfg.ocultas(), 0, arquitetura, 1, cfg.ocultas().length);
        arquitetura[arquitetura.length - 1] = saidas;
        System.out.println("\n--------------------------------------------------------------");
        System.out.println("Configuracao " + cfg.nome() + " | arquitetura "
                + Arrays.toString(arquitetura) + " | taxa " + cfg.taxa()
                + " | lote " + cfg.lote() + " | momento " + cfg.momento()
                + " | L2 " + cfg.l2() + " | aumento " + cfg.aumento());
        MLP net = new MLP(arquitetura, cfg.taxa(), cfg.oculta(), cfg.saida(), SEMENTE);
        long t0 = System.nanoTime();
        net.fit(treino, validacao, cfg, classes);
        double segundos = (System.nanoTime() - t0) / 1e9;
        Prediction[] pv = net.inferAll(validacao);
        Metrics mv = metricas(validacao, pv, saidas);
        return new Result(cfg, net, mv, net.perdaMedia(validacao, pv), segundos,
                List.copyOf(net.log));
    }

    /**
     * Grava o historico de uma configuracao em CSV.
     *
     * @param nome identificacao do experimento
     * @param logs registros por epoca
     * @throws IOException se a gravacao falhar
     */
    static void gravarHistorico(String nome, List<EpochLog> logs) throws IOException {
        Files.createDirectories(SAIDA);
        StringBuilder sb = new StringBuilder(
                "epoca,taxa,perda_treino,perda_validacao,acuracia_treino,acuracia_validacao,"
                + "f1_macro_validacao,segundos\n");
        for (EpochLog e : logs) {
            sb.append(e.epoca()).append(',').append(fmt(e.taxa())).append(',')
              .append(fmt(e.perdaTreino())).append(',').append(fmt(e.perdaValidacao())).append(',')
              .append(fmt(e.acuraciaTreino())).append(',').append(fmt(e.acuraciaValidacao())).append(',')
              .append(fmt(e.f1Validacao())).append(',').append(fmt(e.segundos())).append('\n');
        }
        Path p = SAIDA.resolve("historico_" + nome + ".csv");
        Files.writeString(p, sb.toString());
        System.out.println("Gravado: " + p.toAbsolutePath());
    }

    /**
     * Formata um numero para CSV com ponto decimal.
     *
     * @param v valor
     * @return texto formatado, vazio quando NaN
     */
    static String fmt(double v) {
        return Double.isNaN(v) ? "" : String.format(Locale.ROOT, "%.6f", v);
    }

    /**
     * Grava as metricas de um conjunto em CSV (por classe e agregadas).
     *
     * @param nome nome do arquivo, sem extensao
     * @param m metricas
     * @param classes nomes das classes
     * @throws IOException se a gravacao falhar
     */
    static void gravarMetricas(String nome, Metrics m, List<String> classes) throws IOException {
        Files.createDirectories(SAIDA);
        StringBuilder sb = new StringBuilder("classe,suporte,precision,recall,f1,especificidade\n");
        for (int i = 0; i < classes.size(); i++) {
            sb.append(classes.get(i)).append(',').append(m.support[i]).append(',')
              .append(fmt(m.precision[i])).append(',').append(fmt(m.recall[i])).append(',')
              .append(fmt(m.f1[i])).append(',').append(fmt(m.specificity[i])).append('\n');
        }
        sb.append("MACRO,").append(m.total).append(',').append(fmt(m.macroPrecision)).append(',')
          .append(fmt(m.macroRecall)).append(',').append(fmt(m.macroF1)).append(',')
          .append(fmt(m.macroSpecificity)).append('\n');
        sb.append("PONDERADA,").append(m.total).append(',').append(fmt(m.weightedPrecision)).append(',')
          .append(fmt(m.weightedRecall)).append(',').append(fmt(m.weightedF1)).append(",\n");
        sb.append("ACURACIA,").append(m.total).append(',').append(fmt(m.accuracy)).append(",,,\n");
        sb.append("ACURACIA_BALANCEADA,").append(m.total).append(',')
          .append(fmt(m.balancedAccuracy)).append(",,,\n");
        Path p = SAIDA.resolve("metricas_" + nome + ".csv");
        Files.writeString(p, sb.toString());
        System.out.println("Gravado: " + p.toAbsolutePath());
        // Matriz de confusao em CSV: contagens e versao normalizada.
        StringBuilder mc = new StringBuilder("real\\previsto," + String.join(",", classes) + "\n");
        for (int i = 0; i < classes.size(); i++) {
            mc.append(classes.get(i));
            for (int j = 0; j < classes.size(); j++) {
                mc.append(',').append(m.matrix[i][j]);
            }
            mc.append('\n');
        }
        mc.append("\nnormalizada por classe real\n");
        mc.append("real\\previsto," + String.join(",", classes) + "\n");
        for (int i = 0; i < classes.size(); i++) {
            mc.append(classes.get(i));
            for (int j = 0; j < classes.size(); j++) {
                mc.append(',').append(fmt(m.normalized[i][j]));
            }
            mc.append('\n');
        }
        Path pm = SAIDA.resolve("matriz_confusao_" + nome + ".csv");
        Files.writeString(pm, mc.toString());
        System.out.println("Gravado: " + pm.toAbsolutePath());
    }

    /**
     * Seleciona amostras de teste para a demonstracao, alternando acertos e erros.
     *
     * @param teste conjunto de teste
     * @param previsoes previsoes correspondentes
     * @param quantidade numero desejado de exemplos
     * @param selecionadas saida: amostras escolhidas
     * @param escolhidas saida: previsoes das amostras escolhidas
     */
    static void selecionarDemonstracao(List<Sample> teste, Prediction[] previsoes, int quantidade,
                                       List<Sample> selecionadas, List<Prediction> escolhidas) {
        List<Integer> acertos = new ArrayList<>(), erros = new ArrayList<>();
        for (int i = 0; i < teste.size(); i++) {
            (previsoes[i].classe() == teste.get(i).label() ? acertos : erros).add(i);
        }
        // Mais confiantes primeiro, para ilustrar acertos claros e erros graves.
        Comparator<Integer> porConfianca =
                Comparator.comparingDouble((Integer i) -> -previsoes[i].confianca());
        acertos.sort(porConfianca);
        erros.sort(porConfianca);
        int metade = quantidade / 2;
        int nAcertos = Math.min(metade, acertos.size());
        int nErros = Math.min(quantidade - nAcertos, erros.size());
        nAcertos = Math.min(acertos.size(), quantidade - nErros);
        List<Integer> escolha = new ArrayList<>();
        for (int i = 0; i < nAcertos; i++) {
            escolha.add(acertos.get(i * Math.max(1, acertos.size() / Math.max(1, nAcertos))
                    % acertos.size()));
        }
        for (int i = 0; i < nErros; i++) {
            escolha.add(erros.get(i * Math.max(1, erros.size() / Math.max(1, nErros)) % erros.size()));
        }
        for (int i : escolha) {
            selecionadas.add(teste.get(i));
            escolhidas.add(previsoes[i]);
        }
    }

    /**
     * Comando {@code experiments}: executa todas as configuracoes sobre a mesma
     * divisao de dados, escolhe a melhor pela validacao e so entao usa o teste.
     *
     * @param dataset diretorio da base
     * @param epocas numero de epocas de cada configuracao
     * @param gui true para abrir a interface Swing ao final
     * @throws Exception se houver falha de leitura ou gravacao
     */
    static void experiments(Path dataset, int epocas, boolean gui) throws Exception {
        ambiente();
        Files.createDirectories(SAIDA);
        // A base bruta e carregada uma vez por representacao e reaproveitada;
        // a divisao e sempre a mesma, garantida pela semente unica.
        Map<Entrada, Dataset> bruto = new LinkedHashMap<>();
        Map<String, Object[]> preparado = new LinkedHashMap<>();
        List<Config> configs = configuracoes(epocas);
        List<Result> resultados = new ArrayList<>();
        List<Normalizer> normalizadores = new ArrayList<>();
        List<Split> divisoes = new ArrayList<>();
        Dataset data = null;
        for (Config cfg : configs) {
            String chave = cfg.entrada() + "/" + cfg.aumento();
            Object[] base = preparado.get(chave);
            if (base == null) {
                base = preparar(dataset, cfg.entrada(), cfg.aumento(), bruto);
                preparado.put(chave, base);
            }
            data = (Dataset) base[0];
            Split usada = (Split) base[1];
            Normalizer usado = (Normalizer) base[2];
            Result r = treinar(cfg, usada.treino(), usada.validacao(), data.classes(),
                    cfg.entrada().dimensao());
            resultados.add(r);
            divisoes.add(usada);
            normalizadores.add(usado);
            printMetrics("VALIDACAO - " + cfg.nome(), r.validacao(), data.classes());
            gravarHistorico(cfg.nome(), r.historico());
            saveReport(curvaImagem(cfg.nome(), r.historico()),
                    SAIDA.resolve("curva_" + cfg.nome() + ".png"));
            saveReport(reportImage("Validacao - " + cfg.nome(), r.validacao(), data.classes()),
                    SAIDA.resolve("metricas_validacao_" + cfg.nome() + ".png"));
            gravarMetricas("validacao_" + cfg.nome(), r.validacao(), data.classes());
        }
        // Criterio de selecao: maior F1-score macro de validacao (trata as classes
        // com o mesmo peso); empate resolvido pela menor perda de validacao.
        int melhor = 0;
        for (int i = 1; i < resultados.size(); i++) {
            Metrics a = resultados.get(i).validacao(), b = resultados.get(melhor).validacao();
            if (a.macroF1 > b.macroF1
                    || (a.macroF1 == b.macroF1
                        && resultados.get(i).perdaValidacao() < resultados.get(melhor).perdaValidacao())) {
                melhor = i;
            }
        }
        StringBuilder csv = new StringBuilder(
                "configuracao,arquitetura,taxa,epocas,melhor_epoca,lote,momento,l2,aumento,segundos,"
                + "perda_validacao,acuracia_validacao,f1_macro_validacao,selecionada\n");
        for (int i = 0; i < resultados.size(); i++) {
            Result r = resultados.get(i);
            csv.append(r.cfg().nome()).append(',')
               .append(r.cfg().arquitetura(r.cfg().entrada().dimensao(),
                       data.classes().size())).append(',')
               .append(fmt(r.cfg().taxa())).append(',').append(r.cfg().epocas()).append(',')
               .append(r.net().melhorEpoca).append(',')
               .append(r.cfg().lote()).append(',').append(fmt(r.cfg().momento())).append(',')
               .append(fmt(r.cfg().l2())).append(',').append(r.cfg().aumento()).append(',')
               .append(fmt(r.segundos())).append(',').append(fmt(r.perdaValidacao())).append(',')
               .append(fmt(r.validacao().accuracy)).append(',')
               .append(fmt(r.validacao().macroF1)).append(',')
               .append(i == melhor).append('\n');
        }
        Path pc = SAIDA.resolve("comparativo_experimentos.csv");
        Files.writeString(pc, csv.toString());
        System.out.println("Gravado: " + pc.toAbsolutePath());
        BufferedImage comparativo = comparativoImagem(resultados, data.classes().size(), melhor);
        BufferedImage evolucao = evolucaoImagem(resultados, melhor);
        saveReport(evolucao, SAIDA.resolve("evolucao_experimentos.png"));
        saveReport(comparativo, SAIDA.resolve("comparativo_experimentos.png"));

        Result escolhido = resultados.get(melhor);
        Split usada = divisoes.get(melhor);
        System.out.println("\n==============================================================");
        System.out.println("Configuracao selecionada pela validacao: " + escolhido.cfg().nome()
                + " | F1 macro val = " + pct(escolhido.validacao().macroF1));
        System.out.println("Avaliacao final no conjunto de TESTE (usado uma unica vez)");
        escolhido.net().saveModel(SAIDA.resolve("modelo.mlp"), data.classes(),
                LARGURA, ALTURA, RGB, normalizadores.get(melhor), escolhido.cfg().entrada());

        Prediction[] pTreino = escolhido.net().inferAll(usada.treino());
        Metrics mTreino = metricas(usada.treino(), pTreino, data.classes().size());
        Prediction[] pTeste = escolhido.net().inferAll(usada.teste());
        Metrics mTeste = metricas(usada.teste(), pTeste, data.classes().size());
        printMetrics("TREINO - " + escolhido.cfg().nome(), mTreino, data.classes());
        printMetrics("TESTE - " + escolhido.cfg().nome(), mTeste, data.classes());
        BufferedImage relTreino = reportImage("Treino - " + escolhido.cfg().nome(), mTreino, data.classes());
        BufferedImage relTeste = reportImage("Teste - " + escolhido.cfg().nome(), mTeste, data.classes());
        saveReport(relTreino, SAIDA.resolve("metricas_treino_melhor.png"));
        saveReport(relTeste, SAIDA.resolve("metricas_teste_melhor.png"));
        gravarMetricas("treino_melhor", mTreino, data.classes());
        gravarMetricas("teste_melhor", mTeste, data.classes());

        List<Sample> demoAmostras = new ArrayList<>();
        List<Prediction> demoPrevisoes = new ArrayList<>();
        selecionarDemonstracao(usada.teste(), pTeste, 8, demoAmostras, demoPrevisoes);
        BufferedImage folha = predicoesImagem(demoAmostras, demoPrevisoes, data.classes());
        saveReport(folha, SAIDA.resolve("predicoes_teste.png"));
        imprimirDemonstracao(demoAmostras, demoPrevisoes, data.classes());

        if (gui) {
            Map<String, BufferedImage> abas = new LinkedHashMap<>();
            abas.put("Curva", curvaImagem(escolhido.cfg().nome(), escolhido.historico()));
            abas.put("Comparativo", comparativo);
            abas.put("Metricas treino", relTreino);
            abas.put("Metricas teste", relTeste);
            abas.put("Predicoes", folha);
            escolhido.net().visualize(abas);
        }
    }

    /**
     * Imprime no terminal a tabela da demonstracao pratica.
     *
     * @param amostras amostras escolhidas
     * @param previsoes previsoes correspondentes
     * @param classes nomes das classes
     */
    static void imprimirDemonstracao(List<Sample> amostras, List<Prediction> previsoes,
                                     List<String> classes) {
        System.out.println("\n=== DEMONSTRACAO: predicoes do conjunto de teste ===");
        System.out.printf("%-42s %-12s %-12s %10s %10s%n",
                "Arquivo", "Real", "Previsto", "Confianca", "Resultado");
        for (int i = 0; i < amostras.size(); i++) {
            Sample s = amostras.get(i);
            Prediction p = previsoes.get(i);
            String arq = s.origem() == null ? "-" : s.origem().getFileName().toString();
            if (arq.length() > 40) {
                arq = arq.substring(0, 38) + "..";
            }
            System.out.printf(Locale.ROOT, "%-42s %-12s %-12s %9.1f%% %10s%n", arq,
                    classes.get(s.label()), classes.get(p.classe()), 100 * p.confianca(),
                    p.classe() == s.label() ? "ACERTO" : "ERRO");
        }
    }

    /**
     * Comando {@code train}: treina uma unica configuracao e grava os artefatos.
     *
     * @param dataset diretorio da base
     * @param modelo caminho do modelo a gravar
     * @param epocas numero de epocas
     * @param gui true para abrir a interface Swing
     * @param extras imagens avulsas a classificar ao final
     * @throws Exception se houver falha de leitura ou gravacao
     */
    static void train(Path dataset, Path modelo, int epocas, boolean gui, List<Path> extras,
                      String nomeConfig) throws Exception {
        ambiente();
        // Sem --config, usa a ultima versao da sequencia (a melhor conhecida).
        List<Config> todas = configuracoes(epocas);
        Config cfg = nomeConfig == null ? todas.get(todas.size() - 1)
                : todas.stream().filter(c -> c.nome().equalsIgnoreCase(nomeConfig))
                       .findFirst().orElseThrow(() -> new IllegalArgumentException(
                           "Configuracao desconhecida: " + nomeConfig));
        Object[] base = preparar(dataset, cfg.entrada(), cfg.aumento(), new LinkedHashMap<>());
        Dataset data = (Dataset) base[0];
        Split split = (Split) base[1];
        Normalizer norm = (Normalizer) base[2];
        Result r = treinar(cfg, split.treino(), split.validacao(), data.classes(),
                cfg.entrada().dimensao());
        r.net().saveModel(modelo, data.classes(), LARGURA, ALTURA, RGB, norm, cfg.entrada());
        Prediction[] pTreino = r.net().inferAll(split.treino());
        Metrics mTreino = metricas(split.treino(), pTreino, data.classes().size());
        Prediction[] pTeste = r.net().inferAll(split.teste());
        Metrics mTeste = metricas(split.teste(), pTeste, data.classes().size());
        printMetrics("TREINO", mTreino, data.classes());
        printMetrics("VALIDACAO", r.validacao(), data.classes());
        printMetrics("TESTE", mTeste, data.classes());
        gravarHistorico(cfg.nome(), r.historico());
        gravarMetricas("treino", mTreino, data.classes());
        gravarMetricas("teste", mTeste, data.classes());
        BufferedImage curva = curvaImagem(cfg.nome(), r.historico());
        BufferedImage relTreino = reportImage("Treino", mTreino, data.classes());
        BufferedImage relTeste = reportImage("Teste", mTeste, data.classes());
        saveReport(curva, SAIDA.resolve("curva_" + cfg.nome() + ".png"));
        saveReport(relTreino, SAIDA.resolve("metricas_treino.png"));
        saveReport(relTeste, SAIDA.resolve("metricas_teste.png"));
        List<Sample> demoAmostras = new ArrayList<>();
        List<Prediction> demoPrevisoes = new ArrayList<>();
        selecionarDemonstracao(split.teste(), pTeste, 8, demoAmostras, demoPrevisoes);
        BufferedImage folha = predicoesImagem(demoAmostras, demoPrevisoes, data.classes());
        saveReport(folha, SAIDA.resolve("predicoes_teste.png"));
        imprimirDemonstracao(demoAmostras, demoPrevisoes, data.classes());
        SavedModel sm = new SavedModel(r.net(), data.classes(), LARGURA, ALTURA, RGB, norm,
                cfg.entrada());
        for (Path p : extras) {
            predictImage(sm, p);
        }
        if (gui) {
            Map<String, BufferedImage> abas = new LinkedHashMap<>();
            abas.put("Curva", curva);
            abas.put("Metricas treino", relTreino);
            abas.put("Metricas teste", relTeste);
            abas.put("Predicoes", folha);
            r.net().visualize(abas);
        }
    }

    /**
     * Comando {@code demo}: reconstroi a mesma divisao e gera a folha de predicoes
     * a partir de um modelo ja treinado.
     *
     * @param modelo caminho do modelo
     * @param dataset diretorio da base
     * @param quantidade numero de exemplos
     * @throws Exception se houver falha de leitura ou gravacao
     */
    static void demo(Path modelo, Path dataset, int quantidade) throws Exception {
        SavedModel sm = loadModel(modelo);
        Dataset data = load(dataset, sm.entrada(), MAX_POR_CLASSE, SEMENTE);
        Split split = dividir(data, data.classes().size(), P_TREINO, P_VALIDACAO, SEMENTE);
        List<Sample> teste = new ArrayList<>(split.teste());
        if (sm.norm() != null) {
            normalizar(sm.norm(), teste);
        }
        Prediction[] p = sm.network().inferAll(teste);
        Metrics m = metricas(teste, p, data.classes().size());
        printMetrics("TESTE (modelo carregado)", m, data.classes());
        List<Sample> amostras = new ArrayList<>();
        List<Prediction> previsoes = new ArrayList<>();
        selecionarDemonstracao(teste, p, quantidade, amostras, previsoes);
        saveReport(predicoesImagem(amostras, previsoes, data.classes()),
                SAIDA.resolve("predicoes_teste.png"));
        imprimirDemonstracao(amostras, previsoes, data.classes());
    }

    /**
     * Comando {@code avaliar}: aplica um modelo ja treinado a uma pasta externa,
     * totalmente separada da base de treinamento.
     *
     * <p>Se a pasta contiver subpastas com os mesmos nomes das classes do modelo,
     * essas subpastas sao tratadas como rotulos verdadeiros e o comando calcula
     * todas as metricas (matriz de confusao, precision, recall, F1,
     * especificidade). Imagens soltas, ou em subpastas que o modelo nao conhece,
     * sao apenas classificadas e listadas separadamente.
     *
     * @param modelo caminho do modelo treinado
     * @param pasta diretorio com as imagens a analisar
     * @param quantidade numero de exemplos na folha de demonstracao
     * @throws Exception se houver falha de leitura ou gravacao
     */
    static void avaliar(Path modelo, Path pasta, int quantidade) throws Exception {
        SavedModel sm = loadModel(modelo);
        System.out.println("Modelo: " + modelo.toAbsolutePath()
                + " | classes: " + sm.classes());
        List<Path> dirs;
        try (Stream<Path> s = Files.list(pasta)) {
            dirs = s.filter(Files::isDirectory).sorted().toList();
        }
        List<Sample> rotuladas = new ArrayList<>();
        List<Path> desconhecidas = new ArrayList<>();
        // Imagens soltas na raiz da pasta: sem rotulo declarado.
        try (Stream<Path> s = Files.list(pasta)) {
            s.filter(Files::isRegularFile)
             .filter(p -> p.getFileName().toString().toLowerCase(Locale.ROOT)
                     .matches(".*\\.(png|jpg|jpeg|bmp|gif)"))
             .sorted().forEach(desconhecidas::add);
        }
        for (Path dir : dirs) {
            String nome = dir.getFileName().toString();
            int idx = -1;
            for (int i = 0; i < sm.classes().size(); i++) {
                if (sm.classes().get(i).equalsIgnoreCase(nome)) {
                    idx = i;
                    break;
                }
            }
            if (idx < 0) {
                System.out.println("Aviso: a pasta '" + nome
                        + "' nao corresponde a nenhuma classe do modelo; "
                        + "as imagens serao apenas classificadas.");
                desconhecidas.addAll(listarImagens(dir));
                continue;
            }
            final int label = idx;
            for (Path p : listarImagens(dir)) {
                try {
                    double[] x = extrair(p, sm.entrada(), false);
                    if (sm.norm() != null) {
                        sm.norm().apply(x);
                    }
                    rotuladas.add(new Sample(x, label, p, false));
                } catch (Exception ex) {
                    System.err.println("Ignorada: " + p + " | " + ex.getMessage());
                }
            }
        }
        System.out.printf("Imagens rotuladas: %d | sem rotulo: %d%n",
                rotuladas.size(), desconhecidas.size());
        Files.createDirectories(SAIDA);
        String tag = pasta.getFileName().toString().toLowerCase(Locale.ROOT);

        if (!rotuladas.isEmpty()) {
            Prediction[] p = sm.network().inferAll(rotuladas);
            Metrics m = metricas(rotuladas, p, sm.classes().size());
            printMetrics("PASTA EXTERNA: " + pasta.getFileName(), m, sm.classes());
            saveReport(reportImage("Pasta externa - " + pasta.getFileName(), m, sm.classes()),
                    SAIDA.resolve("metricas_" + tag + ".png"));
            gravarMetricas(tag, m, sm.classes());
            // Planilha com o resultado de cada imagem.
            StringBuilder csv = new StringBuilder("arquivo,classe_real,classe_prevista,confianca,acerto\n");
            for (int i = 0; i < rotuladas.size(); i++) {
                Sample s = rotuladas.get(i);
                csv.append(s.origem()).append(',')
                   .append(sm.classes().get(s.label())).append(',')
                   .append(sm.classes().get(p[i].classe())).append(',')
                   .append(fmt(p[i].confianca())).append(',')
                   .append(p[i].classe() == s.label()).append('\n');
            }
            Path pc = SAIDA.resolve("predicoes_" + tag + ".csv");
            Files.writeString(pc, csv.toString());
            System.out.println("Gravado: " + pc.toAbsolutePath());
            List<Sample> amostras = new ArrayList<>();
            List<Prediction> previsoes = new ArrayList<>();
            selecionarDemonstracao(rotuladas, p, quantidade, amostras, previsoes);
            saveReport(predicoesImagem(amostras, previsoes, sm.classes()),
                    SAIDA.resolve("predicoes_" + tag + ".png"));
            imprimirDemonstracao(amostras, previsoes, sm.classes());
        }
        if (!desconhecidas.isEmpty()) {
            System.out.println("\n=== Imagens sem rotulo declarado ===");
            for (Path p : desconhecidas) {
                predictImage(sm, p);
            }
        }
    }

    /**
     * Classifica uma imagem com os parametros de pre-processamento do modelo.
     *
     * @param model rede treinada e seus metadados
     * @param image caminho da imagem a classificar
     * @throws Exception se a imagem nao puder ser lida
     */
    static void predictImage(SavedModel model, Path image) throws Exception {
        double[] x = extrair(image, model.entrada(), false);
        if (model.norm() != null) {
            model.norm().apply(x);
        }
        double[] scores = model.network().forward(x);
        int k = argmax(scores);
        System.out.printf(Locale.ROOT, "Imagem: %s | Predicao: %s | Confianca: %.2f%%%n",
                image, model.classes().get(k), 100 * scores[k]);
        Integer[] ordem = IntStream.range(0, scores.length).boxed().toArray(Integer[]::new);
        Arrays.sort(ordem, (a, b) -> Double.compare(scores[b], scores[a]));
        for (int j = 0; j < Math.min(3, ordem.length); j++) {
            System.out.printf(Locale.ROOT, "  %d. %-12s %.4f%n",
                    j + 1, model.classes().get(ordem[j]), scores[ordem[j]]);
        }
    }

    /** Mostra as formas de uso aceitas. */
    static void uso() {
        System.out.println("""
            Uso:
              java MLP stats       <dataset>
              java MLP train       <dataset> [modelo.mlp] [--epocas N] [--config NOME] [--gui]
              java MLP experiments <dataset> [--epocas N] [--gui]
              java MLP predict     <modelo.mlp> <imagem|pasta...>
              java MLP avaliar     <modelo.mlp> <pasta> [--n N]
              java MLP demo        <modelo.mlp> <dataset> [--n N]
            Versoes disponiveis em --config (ver secao de experimentos do relatorio):
              V0-sigmoide-erro-quadratico  V1-softmax-minilote  V2-taxa-alta
              V3-L2-aumento  V4-dropout-alto  V5-hog-cor  V6-hog-cor-aumento
            Exemplos:
              java -cp . MLP experiments DataBase --epocas 20
              java -cp . MLP avaliar resultados/modelo.mlp DataPrediction
              java -cp . MLP predict resultados/modelo.mlp DataPrediction/Gato/1.jpg
            """);
    }

    /**
     * Ponto de entrada da aplicacao.
     *
     * @param args comando e respectivos argumentos (ver {@link #uso()})
     * @throws Exception se houver falha de leitura, treinamento ou exportacao
     */
    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            uso();
            return;
        }
        String cmd = args[0].toLowerCase(Locale.ROOT);
        switch (cmd) {
            case "stats" -> {
                if (args.length < 2) {
                    uso();
                    return;
                }
                stats(caminhoValido(args[1]));
            }
            case "experiments" -> experiments(caminhoValido(args[1]),
                    opcaoInt(args, "--epocas", 30), temOpcao(args, "--gui"));
            case "train" -> {
                if (args.length < 2) {
                    uso();
                    return;
                }
                Path modelo = args.length > 2 && !args[2].startsWith("--")
                        ? Path.of(args[2]) : SAIDA.resolve("modelo.mlp");
                List<Path> extras = new ArrayList<>();
                for (int i = 2; i < args.length; i++) {
                    if (args[i].startsWith("--")) {
                        if (!args[i].equalsIgnoreCase("--gui")) {
                            i++;                   // pula o valor da opcao
                        }
                    } else if (!args[i].equals(modelo.toString())) {
                        extras.add(Path.of(args[i]));
                    }
                }
                train(caminhoValido(args[1]), modelo, opcaoInt(args, "--epocas", 30),
                        temOpcao(args, "--gui"), extras, opcaoTexto(args, "--config", null));
            }
            case "predict" -> {
                if (args.length < 3) {
                    System.err.println("Uso: java MLP predict modelo.mlp imagem.jpg [imagem...]");
                    return;
                }
                SavedModel model = loadModel(Path.of(args[1]));
                for (int i = 2; i < args.length; i++) {
                    Path alvo = Path.of(args[i]);
                    if (Files.isDirectory(alvo)) {
                        // Pasta: classifica todas as imagens, inclusive em subpastas.
                        for (Path img : listarImagens(alvo)) {
                            predictImage(model, img);
                        }
                    } else {
                        predictImage(model, alvo);
                    }
                }
            }
            case "avaliar" -> {
                if (args.length < 3) {
                    System.err.println("Uso: java MLP avaliar modelo.mlp pasta [--n N]");
                    return;
                }
                avaliar(Path.of(args[1]), caminhoValido(args[2]), opcaoInt(args, "--n", 8));
            }
            case "demo" -> {
                if (args.length < 3) {
                    System.err.println("Uso: java MLP demo modelo.mlp dataset [--n N]");
                    return;
                }
                demo(Path.of(args[1]), caminhoValido(args[2]), opcaoInt(args, "--n", 8));
            }
            default -> {
                // Compatibilidade: primeiro argumento e o proprio diretorio da base.
                Path dataset = Path.of(args[0]);
                if (!Files.isDirectory(dataset)) {
                    uso();
                    return;
                }
                List<Path> extras = new ArrayList<>();
                for (int i = 1; i < args.length; i++) {
                    extras.add(Path.of(args[i]));
                }
                train(caminhoValido(args[0]), SAIDA.resolve("modelo.mlp"), 30, true, extras, null);
            }
        }
    }

    /**
     * Verifica se um argumento e numerico (usado na leitura das opcoes).
     *
     * @param s texto
     * @return true quando representa um inteiro
     */
    static boolean ehNumero(String s) {
        return s.matches("-?\\d+");
    }

    /**
     * Valida e normaliza o caminho da base de dados.
     *
     * @param texto caminho informado
     * @return caminho absoluto validado
     */
    static Path caminhoValido(String texto) {
        Path p = Path.of(texto).toAbsolutePath().normalize();
        if (!Files.isDirectory(p) || !Files.isReadable(p)) {
            throw new IllegalArgumentException(
                    "Dataset inexistente, inacessivel ou nao e um diretorio: " + p);
        }
        System.out.println("Dataset: " + p);
        return p;
    }
}
