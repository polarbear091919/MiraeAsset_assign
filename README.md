# Mini-Factory: 섹터 모멘텀 전략 파이프라인

데이터 설계, 재현성, 과최적화 방지에 중점을 둔 End-to-end 퀀트 투자 파이프라인

---

## 한 줄 실행

```bash
python run.py --start 2000-01-01 --end 2024-12-01 --update
```

명령어 실행 시:
1. Yahoo Finance에서 10개 ETF 주가 데이터 수집
2. FRED에서 3개 매크로 지표 수집 (이번 투자 전략에서는 활용되지 않음)
3. 11개 데이터 품질 체크 실행
4. 피처 엔지니어링 (모멘텀, 변동성, 매크로 지표)
5. Walk-forward 최적화로 전략 가중치 생성
6. 거래비용 포함 일별 백테스트 실행
7. Markdown 리포트 및 차트 생성

---

## 성과 요약 (2000-2024, 25년)

| 지표 | SPY (벤치마크) | 모멘텀 전략 |
|------|----------------|-------------|
| **누적 수익률** | 574% | **841%** |
| **CAGR** | 7.98% | **9.43%** |
| **Sharpe Ratio** | 0.484 | **0.591** |
| **최대 낙폭 (MDD)** | -55.19% | **-44.54%** |
| **초과 CAGR** | - | **+0.72%** |
| **Information Ratio** | - | **0.145** |

모멘텀 전략이 SPY 대비 높은 수익률과 낮은 낙폭을 기록했습니다.

### 누적 수익률 비교 (전략 vs 벤치마크)

![Equity Curve](docs/equity_curve_net.png)

---

## 프로젝트 구조

```
MiraeAsset/
├── run.py                    # 메인 CLI 진입점
├── requirements.txt          # Python 의존성
├── README.md                 # 이 파일
│
├── src/
│   ├── config.py             # 전역 설정 (티커, 파라미터)
│   ├── paths.py              # 경로 관리
│   ├── logging_utils.py      # 로깅 설정
│   │
│   ├── data/
│   │   ├── sources.py        # 데이터 수집기 (Yahoo Finance, FRED)
│   │   ├── ingest.py         # 증분 업데이트 포함 수집 데이터 관리
│   │   └── quality.py        # 11개 데이터 품질 체크
│   │
│   ├── db/
│   │   ├── schema.py         # SQLite 스키마 정의
│   │   └── store.py          # 데이터베이스 CRUD 연산
│   │
│   ├── features/
│   │   └── build.py          # 피처 엔지니어링 (모멘텀, 변동성, 매크로)
│   │
│   ├── strategies/
│   │   └── momentum.py       # Walk-forward 최적화 포함 섹터 모멘텀
│   │
│   ├── backtest/
│   │   ├── config.py         # 백테스트 설정
│   │   ├── engine.py         # 일별 백테스트 엔진
│   │   └── metrics.py        # 성과 지표 계산
│   │
│   └── report/
│       ├── plots.py          # 수익률 곡선, 낙폭 차트
│       └── render_md.py      # Markdown 리포트 생성
│
├── data/
│   └── mini_factory.sqlite   # SQLite 데이터베이스 (자동 생성)
│
├── docs/
│   └── schema.md             # 스키마 문서
│
├── runs/                     # 자동 저장되는 실행 결과물
│   └── {timestamp}/
│       ├── params.json       # 실행 파라미터
│       └── artifacts/
│           ├── report.md
│           ├── equity_curve_net.png
│           └── ...
│

```

---

## 파이프라인 단계 (Step 1-8)

### Step 1-2: 인프라 구축
- **CLI 진입점** (`run.py`): `--start`, `--end`, `--update` 옵션
- **SQLite 스키마** (`src/db/schema.py`): 적절한 키를 가진 6개 테이블

### Step 3: 데이터 수집 (2개 소스)
| 소스 | 데이터 | 테이블 |
|------|--------|--------|
| Yahoo Finance | 10개 ETF 일별 OHLCV | `prices_daily` |
| FRED | GS10, GS1M, VIXCLS | `macro_daily` |

**증분 업데이트**: `load_state` 테이블을 사용하여 티커/시리즈별 마지막 수집 날짜 추적

### Step 4: 데이터 품질 체크 (11개)
| 체크 | 데이터셋 | 설명 |
|------|----------|------|
| `duplicate_keys` | prices | 기본 키 유일성 검사 |
| `missing_values_critical` | prices | close/adj_close 결측값 검사 |
| `nonpositive_prices` | prices | 가격 > 0 검증 |
| `weekend_rows` | prices | 비거래일 감지 |
| `date_coverage` | prices | 영업일 커버리지 비율 |
| `return_outliers` | prices | 극단 수익률 감지 (\|ret\| > 25%) |
| `duplicate_keys` | macro | 기본 키 유일성 검사 |
| `missing_values` | macro | 결측값 감지 |
| `weekend_rows` | macro | 주말 데이터 감지 |
| `value_ranges` | macro | 합리적 범위 검증 |
| `sudden_spikes` | macro | 비정상 변화 감지 (z-score) |

### Step 5: 피처 엔지니어링
| 피처 | 공식 | 설명 |
|------|------|------|
| `ret_1d` | P(t)/P(t-1) - 1 | 일별 수익률 |
| `vol_20` | std(log_ret, 20) * sqrt(252) | 20일 변동성 |
| `vol_60` | std(log_ret, 60) * sqrt(252) | 60일 변동성 |
| `mom_126_21` | P(t-21)/P(t-126) - 1 | 6개월 모멘텀 (1개월 스킵) |
| `mom_252_21` | P(t-21)/P(t-252) - 1 | 12개월 모멘텀 (1개월 스킵) |
| `term_spread` | GS10 - GS1M | 금리 기간 스프레드 |
| `vix` | VIXCLS | 시장 공포 지수 |

### Step 6: 전략 - 섹터 모멘텀

**투자 유니버스**: S&P 500 섹터 ETF 9개
- XLB (소재), XLE (에너지), XLF (금융), XLI (산업재)
- XLK (기술), XLP (필수소비재), XLU (유틸리티)
- XLV (헬스케어), XLY (임의소비재)

**전략 로직**:
1. 모멘텀 점수로 섹터 순위 산정
2. 상위 5개 섹터 선택
3. 모멘텀의 softmax로 가중치 부여 (tau=2.0)
4. 월간 리밸런싱

**Walk-Forward 최적화**:
```
매년 Y에 대해 (2003년부터 시작):
  - 훈련: Y-3년 ~ Y-1년 (3년)
  - 테스트: Y년 (out-of-sample)
  - 선택: 훈련 Sharpe 기반으로 mom_126_21 vs mom_252_21 중 선택
```

**Look-Ahead 방지**:
- 날짜 t의 가중치는 t-1의 시그널 사용 (1일 지연)

### Step 7: 백테스트 엔진
- 일별 수익률 계산
- 거래비용 모델: 턴오버에 **5 bps 비용 + 5 bps 슬리피지** 적용
- 벤치마크 비교 (SPY buy-and-hold)

### Step 8: 리포트 생성
- 성과 테이블이 포함된 Markdown 리포트
- 수익률 곡선 차트 (전략 vs 벤치마크)
- 낙폭 차트
- 해석 및 한계점 섹션

---

## CLI 옵션

```bash
python run.py [OPTIONS]

옵션:
  --start TEXT         시작 날짜 (YYYY-MM-DD) [기본값: 2015-01-01]
  --end TEXT           종료 날짜 (YYYY-MM-DD) [기본값: 2025-12-01]
  --update             소스에서 새 데이터 수집 (증분)
  --tickers TEXT       쉼표로 구분된 티커 [기본값: config.py]
  --cost_bps FLOAT     거래비용 (bps) [기본값: 5.0]
  --slippage_bps FLOAT 슬리피지 (bps) [기본값: 5.0]
```

**예시**:
```bash
# 데이터 업데이트 포함 전체 파이프라인 (25년)
python run.py --start 2000-01-01 --end 2024-12-01 --update

# 기존 데이터만 사용 (네트워크 호출 없음)
python run.py --start 2000-01-01 --end 2024-12-01

# 커스텀 비용 모델
python run.py --start 2000-01-01 --end 2024-12-01 --cost_bps 10 --slippage_bps 10
```

---

## 출력 결과물

각 실행은 타임스탬프가 포함된 폴더를 생성합니다:

```
runs/20251217_053624_3bf981/
├── params.json                              # 실행 파라미터
└── artifacts/
    ├── ingest_summary.json                  # 수집 통계
    ├── quality_report.json                  # 품질 체크 결과
    ├── quality_report.md                    # 사람이 읽을 수 있는 QC 리포트
    ├── features_summary.json                # 피처 빌드 요약
    ├── weights_momentum_walkforward.csv     # 일별 전략 가중치
    ├── walkforward_momentum_selection.json  # 파라미터 선택 로그
    ├── strategies_summary.json              # 전략 메타데이터
    ├── backtest_metrics.json                # 성과 지표
    ├── backtest_momentum_walkforward_v1_daily.csv   # 일별 손익
    ├── backtest_momentum_walkforward_v1_trades.csv  # 거래 로그
    ├── equity_curve_net.png                 # 수익률 차트
    ├── drawdown_net.png                     # 낙폭 차트
    └── report.md                            # 최종 리포트
```

---

## 데이터베이스 스키마

전체 문서는 [`docs/schema.md`](docs/schema.md)에 있습니다.

| 테이블 | 기본 키 | 설명 |
|--------|---------|------|
| `security_master` | (ticker) | 자산 메타데이터 |
| `prices_daily` | (ticker, date) | 일별 OHLCV 가격 |
| `macro_daily` | (series_id, date) | 매크로 지표 |
| `features_daily` | (ticker, date) | 엔지니어링된 피처 |
| `strategy_weights_daily` | (strategy_id, date, ticker) | 포트폴리오 가중치 |
| `load_state` | (table_name) | 증분 로드 커서 |


## Walk-Forward 파라미터 선택 결과

전략은 훈련 기간 성과를 기반으로 6개월 (mom_126_21)과 12개월 (mom_252_21) 모멘텀 중 자동 선택합니다:

| 기간 | 선택 | 횟수 |
|------|------|------|
| 2000-2002 | mom_252_21 | 3회 (warmup 기본값) |
| 2003-2024 | **mom_126_21** | 17회 (68%) |
| 2003-2024 | mom_252_21 | 5회 (32%) |


## 한계점 및 향후 개선 방향

1. **데이터**: 매크로 데이터 타이밍 단순화 (일별 정렬 및 forward-fill)
2. **단순한 투자전략**: tau 값을 머신러닝을 통한 최적값 탐지하는 방식 또는 모멘텀 팩터에 다른 팩터를 결합하는 방식으로 전략 확장 가능
3. **유니버스**: 9개 섹터 ETF로 제한; 개별 주식으로 확장하여 모멘텀 TOP 100 그룹과 같은 형식으로 투자전략 적용 가능
4. **견고성**: 파라미터 민감도 및 하위 기간 분석 추가 가능
