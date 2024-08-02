from vespa.deployment import VespaDocker
from vespa.package import (
    Component,
    Document,
    Field,
    FieldSet,
    Function,
    GlobalPhaseRanking,
    OnnxModel,
    Parameter,
    RankProfile,
    Schema,
    ApplicationPackage,
    FirstPhaseRanking,
    SecondPhaseRanking,
)

schema = Schema(
    name="doc",
    mode="index",
    document=Document(
        fields=[
            Field(
                name="id",
                type="string",
                indexing=["summary"]
            ),
            Field(name="title",
                  type="string",
                  indexing=["summary", "index"],
                  index="enable-bm25",
                  ),
            Field(name="body",
                  type="array<string>",
                  indexing=["summary", "index"],
                  index="enable-bm25",
                  ),
            Field(
                name="token_embed",
                type="tensor<float>(context{}, d0[512])",
                indexing=["input body", "embed tokenizer context", "attribute", "index"],
                is_document_field=False,
                attribute=["paged"],
            ),
            Field(
                name="token_embed_mini",
                type="tensor<float>(context{}, d0[512])",
                indexing=["input body", "embed token_embed_mini context", "attribute", "index"],
                is_document_field=False,
                attribute=["paged"],
            ),
            Field(
                name="embedding",
                type="tensor<bfloat16>(context{}, x[384])",
                indexing=["input body", 'for_each {(input title || "") . " " . (input body || "")}',"embed e5", "attribute","index"],
                attribute=["distance-metric: angular"],
                is_document_field=False,
            ),
            Field(
                name="colbert",
                type="tensor<int8>(context{}, token{}, v[16])",
                indexing=["input body", "embed colbert context", "attribute"],
                is_document_field=False,
                attribute=["paged"],
            ),
        ]
    ),
    fieldsets=[FieldSet(name="default", fields=["title","body"])],
    models=[
        OnnxModel(
            model_name="crossencoder",
            model_file_path="/home/omertugrul/WSL_Projects/WSL_vespa/model/model_quantized.onnx",
            inputs={
                "input_ids": "input_ids",
                "attention_mask": "attention_mask",
            },
            outputs={"logits": "logits"},
        ),
        
        OnnxModel(
            model_name="minilm",
            model_file_path="/home/omertugrul/WSL_Projects/WSL_vespa/model/model.onnx",
            inputs={
                "input_ids": "input_ids",
                "attention_mask": "attention_mask",
                "token_type_ids": "token_type_ids",
            },
            outputs={"logits": "logits"},
        ),
    ],
)


bert_based_cross_encoder = RankProfile(
    name="e5_colbert_minilm",
    inputs=[
        ("query(q)", "tensor<float>(x[384])"),
        ("query(qt)", "tensor<float>(querytoken{}, v[128])"),
        ("query(qs)", "tensor<float>(d0[64])"),
    ],
    functions=[
        Function(
            name= "best_input",
            expression= "reduce(closest(embedding)*attribute(token_embed_mini), max, context)"
        ),
        Function(
            name="input_ids",
            expression="tokenInputIds(512, query(qs), best_input)",
        ),
        Function(
            name="token_type_ids",
            expression="tokenTypeIds(512, query(qs), best_input)",
        ),
        Function(
            name="attention_mask",
            expression="tokenAttentionMask(512, query(qs), best_input)",
        ),
        Function(name="cos_sim", expression="closeness(field, embedding)"),
        Function(
            name="max_sim_per_context",
            expression="""
                   sum(
                       reduce(
                           sum(
                               query(qt) * unpack_bits(attribute(colbert)) , v
                           ),
                           max, token
                       ),
                       querytoken
                   )
               """,
        ),
        Function(
            name="max_sim", expression="reduce(max_sim_per_context, max, context)"
        ),
    ],
    first_phase=FirstPhaseRanking(expression="cos_sim"),
    second_phase=SecondPhaseRanking(expression="max_sim"),
    global_phase=GlobalPhaseRanking(expression="sigmoid(onnx(minilm){d0:0,d1:0})"),
    match_features=["best_input","cos_sim", "max_sim", "max_sim_per_context","input_ids","token_type_ids","attention_mask"],
)

schema.add_rank_profile(bert_based_cross_encoder)


roberta_based_cross_encoder = RankProfile(
    name="bm25_colbert_mxbai",
    inputs=[
        ("query(q)", "tensor<float>(x[384])"),
        ("query(qt)", "tensor<float>(querytoken{}, v[128])"),
        ("query(qs)", "tensor<float>(d0[64])"),
    ],
    functions=[
        Function(
            name= "best_input",
            expression= "reduce(closest(embedding)*attribute(token_embed), max, context)"
        ),
        Function(
            name="input_ids",
            expression="customTokenInputIds(1, 2, 512, query(qs), best_input)",
        ),

        Function(
            name="bm25_rank",
            expression="bm25(title) + bm25(body)"
        ),
        Function(name="cos_sim", expression="closeness(field, embedding)"),
        Function(
            name="attention_mask",
            expression="tokenAttentionMask(512, query(qs), best_input)",
        ),
        Function(
            name="max_sim_per_context",
            expression="""
                   sum(
                       reduce(
                           sum(
                               query(qt) * unpack_bits(attribute(colbert)) , v
                           ),
                           max, token
                       ),
                       querytoken
                   )
               """,
        ),
        Function(
            name="max_sim", expression="reduce(max_sim_per_context, max,context)"
        ),
    ],
    first_phase=FirstPhaseRanking(expression="bm25_rank"),
    second_phase=SecondPhaseRanking(expression="max_sim"),
    global_phase= GlobalPhaseRanking(expression="sigmoid(onnx(crossencoder).logits{d0:0,d1:0})"),
    match_features=["best_input","bm25_rank", "max_sim", "max_sim_per_context","input_ids","cos_sim","attention_mask"],
)
schema.add_rank_profile(roberta_based_cross_encoder)


e5_colbert = RankProfile(
    name="e5_colbert",
    inputs=[
        ("query(q)", "tensor<float>(x[384])"),
        ("query(qt)", "tensor<float>(querytoken{}, v[128])"),
    ],
    functions=[
        Function(name="cos_sim", expression="closeness(field, embedding)"),
        Function(
            name="max_sim_per_context",
            expression="""
                sum(
                    reduce(
                        sum(
                            query(qt) * unpack_bits(attribute(colbert)) , v
                        ),
                        max, token
                    ),
                    querytoken
                )
            """,
        ),
        Function(
            name="max_sim", expression="reduce(max_sim_per_context, max,context)"
        ),
    ],
    first_phase=FirstPhaseRanking(expression="cos_sim"),
    second_phase=SecondPhaseRanking(expression="max_sim"),
    match_features=["cos_sim", "max_sim", "max_sim_per_context"],
)
schema.add_rank_profile(e5_colbert)

bm25_colbert = RankProfile(
    name="bm25_colbert",
    inputs=[
        ("query(q)", "tensor<float>(x[384])"),
        ("query(qt)", "tensor<float>(querytoken{}, v[128])"),
    ],
    functions=[
        Function(name="bm25_rank", expression="bm25(title) + bm25(body)"),
        Function(
            name="max_sim_per_context",
            expression="""
                sum(
                    reduce(
                        sum(
                            query(qt) * unpack_bits(attribute(colbert)) , v
                        ),
                        max, token
                    ),
                    querytoken
                )
            """,
        ),
        Function(
            name="max_sim", expression="reduce(max_sim_per_context, max,context)"
        ),
    ],
    first_phase=FirstPhaseRanking(expression="bm25_rank"),
    second_phase=SecondPhaseRanking(expression="max_sim"),
    match_features=["bm25_rank", "max_sim", "max_sim_per_context"],
)
schema.add_rank_profile(bm25_colbert)



app_package = ApplicationPackage(
    name="vespawsl",
    schema=[schema],
    components=[
        Component(
            id="tokenizer",
            type="hugging-face-tokenizer",
            parameters=[
                Parameter(
                    "model",
                    {
                        "url": "https://huggingface.co/mixedbread-ai/mxbai-rerank-xsmall-v1/raw/main/tokenizer.json"
                    },
                ),
            ],
        ),
        Component(
            id="e5",
            type="hugging-face-embedder",
            parameters=[
                Parameter(
                    name="transformer-model",
                    args={
                        "url": "https://huggingface.co/intfloat/e5-small-v2/resolve/main/model.onnx"
                    },
                ),
                Parameter(
                    name="tokenizer-model",
                    args={
                        "url": "https://huggingface.co/intfloat/e5-small-v2/raw/main/tokenizer.json"
                    },
                ),
                Parameter(
                    name="prepend",
                    args={},
                    children=[
                        Parameter(name="query", args={}, children="query: "),
                        Parameter(name="document", args={}, children="passage: "),
                    ],
                ),
            ],
        ),
        Component(
            id="colbert",
            type="colbert-embedder",
            parameters=[
                Parameter(
                    name="transformer-model",
                    args={
                        "url": "https://huggingface.co/colbert-ir/colbertv2.0/resolve/main/model.onnx"
                    },
                ),
                Parameter(
                    name="tokenizer-model",
                    args={
                        "url": "https://huggingface.co/colbert-ir/colbertv2.0/raw/main/tokenizer.json"
                    },
                ),
            ],
        ),
        Component(
            id="token_embed_mini",
            type="hugging-face-tokenizer",
            parameters=[
                Parameter(
                    name="model",
                    args={
                        "url": "https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/raw/main/tokenizer.json"
                    },
                ),
            ],
        ),

    ],
)

vespa_docker = VespaDocker(port=2373)

app = vespa_docker.deploy(application_package=app_package)
