# Triagem por MCP e webhook

Esta extensão do projeto pessoal de Daniel Germano foi implementada e testada com assistência de IA. A fila contém cinco chamados sintéticos. O classificador usa pesos já publicados e a busca deste fluxo é lexical. Ambos funcionam sem baixar um LLM.

## Executar as ferramentas por MCP

Com Docker Compose, na raiz do repositório:

```sh
docker compose up -d --wait db
docker compose build tools
docker compose run --rm -T tools
```

O último comando inicia um servidor que aguarda mensagens MCP na entrada padrão. Para conectá-lo a um cliente MCP compatível, use a configuração abaixo e substitua o caminho pelo caminho absoluto do arquivo no seu computador. O banco fica acessível apenas na rede do Compose. As credenciais incluídas servem exclusivamente para a demonstração.

```json
{"mcpServers":{"supportops":{"command":"docker","args":["compose","-f","/caminho/supportops-ai/compose.yaml","run","--rm","-T","tools"]}}}
```

O cliente descobre os esquemas JSON com `tools/list`. Um exemplo de argumentos para `tools/call`:

```json
{"name":"queue_summary","arguments":{"status":"review"}}
```

| Ferramenta | Argumentos JSON | Saída |
|---|---|---|
| classify_ticket | `{"text":"My card was stolen"}` | Intenções candidatas e decisão de aceitar ou encaminhar. O classificador espera inglês. |
| search_knowledge | `{"query":"cobrança duplicada"}` | Procedimentos candidatos e seus IDs, palavra-chave de recuperação e estado de revisão. |
| queue_summary | `{"status":"review"}` | Contagem por fila, inclusive zeros. Aceita open, review e closed. No exemplo, há um chamado em revisão em payments. |

A consulta usa LEFT JOIN, filtro parametrizado e COUNT. O usuário do banco só recebe SELECT. Banco indisponível ou status inválido geram erro de ferramenta. A triagem nunca movimenta dinheiro nem altera um chamado.

## Receber um chamado via n8n

```sh
docker compose up -d --build supportops-api
docker compose run --rm -T n8n import:workflow --input=/examples/triage.json
docker compose run --rm -T n8n publish:workflow --id=SupportOpsTriage1
docker compose up -d n8n
python demo/check_webhook.py
```

Envie um POST a `http://127.0.0.1:5678/webhook/supportops-triagem` com `{"text":"cobrança duplicada"}`. O n8n repassa o texto à API, que devolve candidatos. Antes dessa automação, um atendente precisaria consultar manualmente a base. No fluxo de demonstração, a busca passa a ser automática e o atendente decide qual fonte se aplica. Nenhuma mensagem é enviada ao cliente final.

Para investigar uma falha, use `docker compose ps`, `docker compose logs --tail=60 n8n supportops-api db` e o endpoint `/health` da API na porta 8765. O [teste de integração em Linux](../.github/workflows/integrations.yml) exercita o cliente MCP, a permissão de leitura, o webhook e a restauração dos cinco registros em outro banco. Para parar os serviços preservando os dados, execute `docker compose --profile workflow down`.

## Onde a busca erra

### Como distinguir API indisponível de busca vazia

Na demonstração, uma busca válida sem correspondência retorna HTTP 200 com uma lista vazia. Para testar uma falha de implantação, o CI mantém o n8n em execução, interrompe somente o serviço da API e envia um chamado válido. O teste exige um HTTP 5xx vindo do webhook. Em seguida reinicia a API e repete o teste de ponta a ponta, inclusive a verificação de RB-03. Esse ensaio acontece em um ambiente descartável do GitHub Actions. Acompanhe a etapa “Verify failure and recovery” no histórico de execuções.

Foram definidos nove exemplos com gabarito antes da primeira execução e sete variações antes do ajuste. A avaliação mede o primeiro procedimento recuperado e, nas perguntas sem resposta, a ausência de candidatos. A autoria dos casos e do ajuste é a mesma. As variações são exemplos pequenos de portfólio, sem validação por atendentes independentes.

| Bateria | Primeiro procedimento bancário correto | Fora de escopo sem candidatos |
|---|---:|---:|
| Inicial, código anterior | 1 de 6 | 1 de 3 |
| Mesmos casos, após dar peso aos títulos e intenções e filtrar palavras comuns | 3 de 6 | 3 de 3 |
| Variações, com o código ajustado | 5 de 5 | 1 de 2 |

A frase sobre um débito em duplicidade colocou RB-02 em primeiro e RB-03 em terceiro. Na pergunta sobre telefone perdido, RB-08 ficou fora dos três primeiros. Uma pergunta em inglês sobre uma aula de astronomia retornou RB-07. O cliente recebe `needs_review` inclusive quando encontra documentos. A existência de um procedimento candidato é insuficiente para orientar um cliente.

[Resultados por pergunta](../validacao/resultado_triagem.jsonl) · [Resultados das variações](../validacao/resultado_variacao.jsonl). Para reproduzir, instale as dependências dos dois arquivos requirements e execute `python validacao/avaliar_triagem.py` e `python validacao/avaliar_triagem.py consultas_variacao.json`. O CI compara os resultados observados aos registros publicados.

A demonstração estática no GitHub Pages continua com seu próprio mecanismo de busca. O webhook e o MCP são executados pelo Compose. Os resultados acima medem recuperação de procedimentos. A inferência anterior do agente Ollama está registrada separadamente em [reports/live_evaluation.json](../reports/live_evaluation.json).

Para auditar as métricas da busca, execute `python validacao/medir_busca.py`. O script usa a rota FastAPI e o gabarito das sete variações. Calcula acertos na primeira e nas três primeiras posições, falsos candidatos nas perguntas sem fonte e tempos p50 e p95 de uma passagem. Com sete observações, o p95 é o maior tempo observado. Os tempos incluem o código da aplicação em processo e excluem rede, n8n e geração por LLM.
