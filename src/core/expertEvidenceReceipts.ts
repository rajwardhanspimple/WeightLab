/** Allowlisted summary fields from six independently reviewed, saved QA receipts.\n * See expertEvidence.test.ts: exact source Git blob and projection equality verified in CI.\n * No model data, runtime inputs, local paths, network fetches or editing controls.\n */
export const REVIEWED_EXPERT_RECEIPTS = {
  "olmoeNatural": {
    "path": "studio-native/docs/QA-FOREIGN-COHORT.json",
    "gitBlob": "4ad2d5b4b19850d35cef24aa1f134ce01dac0c4a",
    "summary": {
      "schema": "weightlab-local-cohort-replay-v1",
      "fourArmStandaloneReceiptsCompared": 24,
      "targetsPerArm": 72,
      "knownTargetScoresCompared": 288,
      "even": {
        "meanDeltaNLL": -0.00817667619449088,
        "pairedArticlePercentile95": [
          -0.0415461904810091,
          0.014451100198818477
        ]
      },
      "odd": {
        "meanDeltaNLL": -0.005415569260030791,
        "pairedArticlePercentile95": [
          -0.05431788392798497,
          0.03349797328439298
        ]
      },
      "exposedArticles": 9,
      "directPositions": 11,
      "causallyExposedPositions": 24
    }
  },
  "olmoeMatched": {
    "path": "studio-native/docs/QA-ROUTER-POLICY-COHORT.json",
    "gitBlob": "85c0de361e9386732d7b47306d8ad5576bda245a",
    "summary": {
      "schema": "weightlab.matched-policy-cohort-qa/1",
      "articleCount": 13,
      "knownTargetScores": 273,
      "contrasts": {
        "evenInteraction": {
          "meanDeltaNLL": 0.04594276932024491,
          "pairedArticlePercentile95": [
            -0.04951899237266225,
            0.1816206748871997
          ]
        },
        "evenNatural": {
          "meanDeltaNLL": 0.03441521873029142,
          "pairedArticlePercentile95": [
            0.00022708576901455155,
            0.09377194898355636
          ]
        },
        "evenOffset": {
          "meanDeltaNLL": 0.08035798805053634,
          "pairedArticlePercentile95": [
            -0.04513383027329314,
            0.2729468337501691
          ]
        },
        "oddInteraction": {
          "meanDeltaNLL": 0.08316501619202009,
          "pairedArticlePercentile95": [
            -0.007408989414230995,
            0.2138616331905787
          ]
        },
        "oddNatural": {
          "meanDeltaNLL": 0.02342586082101729,
          "pairedArticlePercentile95": [
            -0.002914076978499428,
            0.07026129839220284
          ]
        },
        "oddOffset": {
          "meanDeltaNLL": 0.10659087701303736,
          "pairedArticlePercentile95": [
            -0.0048708137580137706,
            0.28114237685770355
          ]
        },
        "routerOnly": {
          "meanDeltaNLL": -0.009083717138000071,
          "pairedArticlePercentile95": [
            -0.03137679782550522,
            0.010600565784749634
          ]
        }
      },
      "exposure": {
        "natural": {
          "articles": 6,
          "causallyExposedPositions": 12,
          "directPositions": 9
        },
        "offset": {
          "articles": 11,
          "causallyExposedPositions": 29,
          "directPositions": 24
        }
      },
      "training": false
    }
  },
  "kimiBudget1024": {
    "path": "studio-native/docs/QA-KIMI-RESIDUAL-BUDGET.json",
    "gitBlob": "56bdf347b198075842d81df1fb24b1c3a0ed5173",
    "summary": {
      "schema": "weightlab.kimi-residual-budget-qa/1",
      "independentPrespecifiedControls": {
        "vectors": 6,
        "uniqueCoordinates": 30720,
        "nonzeroRelativeL2": [
          0.99721193,
          1.34781165
        ],
        "zeroExact": true
      },
      "training": false,
      "canStage": false
    }
  },
  "kimiQwen2048": {
    "path": "studio-native/docs/QA-KIMI-QWEN36.json",
    "gitBlob": "8dc0cc48bacc5c42a6291fabcf25a8fcb8b6863e",
    "summary": {
      "schema": "weightlab.kimi-qwen36-qa/1",
      "originalRanges": {
        "schema": "weightlab.qwen36-original-selected-range/1",
        "publisher": "Qwen/Qwen3.6-35B-A3B",
        "revision": "345d467b117d1fd5eda9b879a5988de9ae5f47a7",
        "layer": 0,
        "slot": 0,
        "hidden": 2048,
        "intermediate": 512,
        "verifiedRangeBytes": 7340032,
        "wholeShardsVerified": false,
        "checkpointVerified": false,
        "canStage": false,
        "training": false
      },
      "exactGlobalSwiGLURayWitness": {
        "schema": "weightlab.kimi-global-swiglu-ray-witness/1",
        "numeratorSign": 1,
        "exactGlobalBiasFreeFiniteSwiGLURejected": true,
        "approximateFiniteLimitDiagnostic": {
          "value": 0.004903232334379558
        }
      },
      "independentActualProbes": {
        "outputCoordinates": 61440,
        "routerLogits": 1792,
        "top8Rows": 56,
        "relativeBudgetL2Range": [
          0.97846968,
          1.29451017
        ]
      },
      "training": false,
      "canStage": false,
      "checkpointWrites": false
    }
  },
  "kimiMatchedLiteral": {
    "path": "studio-native/docs/QA-KIMI-WRAPPER-ROUTER.json",
    "gitBlob": "c983d002757c3168142d5af66ae829eb77f741d3",
    "summary": {
      "schema": "weightlab.kimi-wrapper-router-qa/1",
      "controls": {
        "schema": "weightlab.kimi-wrapper-router-controls/1",
        "fullVocabularyValuesChecked": 4472832,
        "orderedRouteIDsChecked": 17472,
        "reportedAllLiteralResults": [
          {
            "control": "early",
            "position": 0,
            "targetId": 418,
            "routerOnly": -0.4348673631172275,
            "prefix": [
              -0.8705391973055292,
              -1.1557516692325294,
              -0.28521247192700017
            ],
            "spread": [
              -0.86783661839549,
              -1.1501266296886392,
              -0.28229001129314923
            ]
          },
          {
            "control": "early",
            "position": 1,
            "targetId": 31551,
            "routerOnly": -0.21555729102701093,
            "prefix": [
              0.30171369563604244,
              0.7561867827176485,
              0.45447308708160605
            ],
            "spread": [
              0.30005490668547274,
              0.7535770941810878,
              0.453522187495615
            ]
          },
          {
            "control": "never",
            "position": 0,
            "targetId": 1,
            "routerOnly": 0,
            "prefix": [
              0,
              0,
              0
            ],
            "spread": [
              0,
              0,
              0
            ]
          },
          {
            "control": "never",
            "position": 1,
            "targetId": 1,
            "routerOnly": 0,
            "prefix": [
              0,
              0,
              0
            ],
            "spread": [
              0,
              0,
              0
            ]
          },
          {
            "control": "late",
            "position": 0,
            "targetId": 0,
            "routerOnly": 0,
            "prefix": [
              0,
              0,
              0
            ],
            "spread": [
              0,
              0,
              0
            ]
          },
          {
            "control": "late",
            "position": 1,
            "targetId": 39,
            "routerOnly": 0,
            "prefix": [
              0,
              0,
              0
            ],
            "spread": [
              0,
              0,
              0
            ]
          },
          {
            "control": "late",
            "position": 2,
            "targetId": 227,
            "routerOnly": 0.32290788961860883,
            "prefix": [
              -0.9541623458477275,
              -1.4106505805754956,
              -0.4564882347277681
            ],
            "spread": [
              -0.9430466173212402,
              -1.3869716686528477,
              -0.44392505133160753
            ]
          },
          {
            "control": "held-gold",
            "position": 0,
            "targetId": 418,
            "routerOnly": -0.4348673631172275,
            "prefix": [
              -0.8705391973055292,
              -1.1557516692325294,
              -0.28521247192700017
            ],
            "spread": [
              -0.86783661839549,
              -1.1501266296886392,
              -0.28229001129314923
            ]
          },
          {
            "control": "held-gold",
            "position": 1,
            "targetId": 227,
            "routerOnly": 0.23138464059915975,
            "prefix": [
              -0.15295737854640734,
              -1.0785659884242804,
              -0.9256086098778731
            ],
            "spread": [
              -0.15283541051207195,
              -1.0785979904386167,
              -0.9257625799265448
            ]
          },
          {
            "control": "threshold-negative",
            "position": 0,
            "targetId": 32,
            "routerOnly": 0,
            "prefix": [
              0,
              0,
              0
            ],
            "spread": [
              0,
              0,
              0
            ]
          },
          {
            "control": "threshold-positive",
            "position": 0,
            "targetId": 32,
            "routerOnly": -0.07312296362736426,
            "prefix": [
              0,
              -0.057341561896015136,
              -0.057341561896015136
            ],
            "spread": [
              0,
              -0.056707917010379916,
              -0.056707917010379916
            ]
          },
          {
            "control": "early-zero-score",
            "position": 0,
            "targetId": 418,
            "routerOnly": 0,
            "prefix": [
              -0.8705391973055292,
              -0.8705391973055292,
              0
            ],
            "spread": [
              -0.86783661839549,
              -0.86783661839549,
              0
            ]
          },
          {
            "control": "early-zero-score",
            "position": 1,
            "targetId": 31551,
            "routerOnly": 0,
            "prefix": [
              0.30171369563604244,
              0.30171369563604244,
              0
            ],
            "spread": [
              0.30005490668547274,
              0.30005490668547274,
              0
            ]
          }
        ]
      },
      "independentRawReceiver": {
        "fullVocabularyValues": 4472832,
        "orderedRoutes": 17472,
        "exactDistributionGuards": 56,
        "contrasts": 208
      },
      "training": false,
      "checkpointWrites": false
    }
  },
  "kimiV6": {
    "path": "studio-native/docs/QA-KIMI-MOEX-V6.json",
    "gitBlob": "f07e369a8bf7688e4b5dc5177fb4f5a86d6ed47f",
    "summary": {
      "schema": "weightlab.kimi-moex-v6-qa/1",
      "independentOriginalReview": {
        "rawPayloadBytes": 99563520,
        "exactChunks": 30,
        "mixtureRows": 72,
        "stageAndSummaryCoordinatesChecked": 1732608,
        "maxCorrectOutputAbsDelta": 1.8735e-16,
        "exactEndpointAndZeroControls": true
      },
      "training": false,
      "routerExecuted": false,
      "wholeCheckpointVerified": false,
      "canStage": false
    }
  }
} as const;
