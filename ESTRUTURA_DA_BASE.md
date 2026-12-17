# Como repor a base de imagens

Esta cópia do trabalho **não inclui as imagens**, para que o pacote caiba em
cerca de 14 MB em vez de 600 MB. Tudo o mais está aqui: código-fonte,
documentação, PDFs, o modelo treinado e todas as evidências de execução.

| Pasta ausente | Conteúdo | Tamanho |
|---|---|---|
| `DataBase/` | 26.109 imagens, 10 subpastas de classes | 564 MB |
| `DataPrediction/` | 70 imagens (7 por classe), pasta de demonstração | 22 MB |

---

## O que ainda funciona sem as imagens

| Comando | Funciona? |
|---|---|
| Compilar (`Ctrl+Shift+B` ou `javac`) | sim |
| Ler os relatórios em `docs/` | sim |
| Conferir as evidências em `resultados/` | sim |
| `predict` sobre **qualquer** imagem solta do seu computador | sim |
| `stats`, `train`, `experiments`, `avaliar`, `demo` | não — precisam das pastas |

Exemplo do que funciona de imediato, usando o modelo treinado que acompanha o
pacote:

```powershell
java -cp bin MLP predict resultados\modelo.mlp C:\caminho\para\uma\foto.jpg
```

---

## Estrutura a recriar

Coloque as duas pastas na **raiz desta pasta**, ao lado de `src/`:

```
Trabalho perceptron/
├── src/            (já está aqui)
├── bin/            (já está aqui)
├── docs/           (já está aqui)
├── resultados/     (já está aqui)
├── .vscode/        (já está aqui)
├── README.md       (já está aqui)
│
├── DataBase/                 ← acrescentar
│   ├── Aranha/      (4.814 imagens)
│   ├── Boi/         (1.859)
│   ├── Borboleta/   (2.105)
│   ├── Cachorro/    (4.856)
│   ├── Carneiro/    (1.813)
│   ├── Cavalo/      (2.616)
│   ├── Elefante/    (1.439)
│   ├── Esquilo/     (1.855)
│   ├── Galinha/     (3.091)
│   └── Gato/        (1.661)
│
└── DataPrediction/           ← acrescentar
    ├── Aranha/      (7 imagens)
    ├── Boi/         (7)
    └── ...          (7 por classe, mesmos nomes de pasta)
```

A regra é só uma: **uma subpasta por classe**. O nome da pasta vira o nome da
classe e a ordem alfabética define o índice do neurônio de saída. Formatos
aceitos: `.jpg`, `.jpeg` e `.png`. As imagens podem ter qualquer resolução — o
programa redimensiona todas antes de usá-las.

> Se você usar outra base, nada no código precisa mudar, desde que haja pelo
> menos três subpastas de classes. A contagem por classe sai do comando
> `java -cp bin MLP stats DataBase`.

---

## Origem da base usada neste trabalho

A base foi fornecida junto ao enunciado da disciplina. Os nomes dos arquivos
indicam duas procedências combinadas: parte segue o padrão do conjunto público
**Animals-10** (Kaggle, Alessio Corrado, licença CC BY-SA 4.0) e parte segue
padrões de coleta por buscador (`OIP-*.jpeg`). Por não haver arquivo de licença
distribuído com a base, ela foi utilizada **exclusivamente para fins
acadêmicos**, sem redistribuição — que é também o motivo de ela não acompanhar
este pacote.

Os números por classe, formatos e resoluções estão registrados em
`resultados/base_estatisticas.csv`, que foi gerado a partir da base real.
