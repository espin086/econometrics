# Shared estimators

## ADDED Requirements

### Requirement: Regression with stated error assumptions

The package SHALL estimate linear models by OLS, WLS, GLS and FGLS and SHALL report which
covariance estimator produced the standard errors.

#### Scenario: OLS matches a hand-computed answer
- **WHEN** `regress` runs on the fixture with a known closed-form solution
- **THEN** coefficients and classical standard errors SHALL match the hand-computed values to 1e-10

#### Scenario: HAC lag rule
- **WHEN** `regress` is asked for HAC errors without a lag count on 100 observations
- **THEN** it SHALL use `floor(4 * (100 / 100) ** (2 / 9)) = 4` lags and SHALL report that number

#### Scenario: Collinearity is reported
- **WHEN** `vif_table` runs on a design where one column is another plus small noise
- **THEN** both columns SHALL have a variance inflation factor above 10

### Requirement: Discrete choice

The package SHALL fit logit and probit models and report average marginal effects.

#### Scenario: Logit recovers simulated coefficients
- **WHEN** a logit is fitted to 20,000 draws from a known logit DGP with a fixed seed
- **THEN** every coefficient SHALL be within three standard errors of its true value

### Requirement: Residual and stationarity diagnostics

The package SHALL provide specification, heteroskedasticity, serial-correlation, normality,
unit-root and cointegration tests, each returning the statistic, the p-value and the null.

#### Scenario: Heteroskedasticity is flagged
- **WHEN** Breusch-Pagan runs on residuals from a DGP whose error variance rises with a regressor
- **THEN** it SHALL reject at the 5% level

#### Scenario: Random walk versus stationary series
- **WHEN** `stationarity` runs on a simulated random walk and on an AR(1) with coefficient 0.5
- **THEN** it SHALL classify the first as non-stationary and the second as stationary

#### Scenario: Cointegrated pair
- **WHEN** Engle-Granger runs on two simulated series that share one stochastic trend
- **THEN** it SHALL reject the null of no cointegration at the 5% level

### Requirement: Panel estimators

The package SHALL fit pooled, fixed-effects and random-effects models and SHALL provide the
Hausman, Mundlak, Wooldridge serial-correlation and Pesaran cross-section dependence tests.

#### Scenario: Fixed effects equals the within estimator
- **WHEN** `fit_panel` fits entity fixed effects on a balanced fixture
- **THEN** the slope SHALL equal OLS on entity-demeaned data to 1e-10

#### Scenario: Hausman rejects under correlated effects
- **WHEN** entity effects are simulated to be correlated with the regressor
- **THEN** `hausman` SHALL reject at the 5% level

### Requirement: Instrumental variables

The package SHALL estimate 2SLS and 3SLS and report the first-stage F statistic.

#### Scenario: 2SLS recovers the effect OLS misses
- **WHEN** an endogenous regressor is simulated with a valid strong instrument
- **THEN** the 2SLS estimate SHALL be within three standard errors of the true effect and the OLS estimate SHALL not

#### Scenario: Weak instrument is reported
- **WHEN** the simulated first-stage F statistic is below 10
- **THEN** the result SHALL mark the instrument as weak

### Requirement: Difference-in-differences, event study and regression discontinuity

The package SHALL estimate a two-group two-period DiD, an event study with leads and lags, and
a sharp regression discontinuity.

#### Scenario: DiD equals the difference of four means
- **WHEN** `did` runs on a 2x2 fixture with no covariates
- **THEN** the estimate SHALL equal `(treated_post - treated_pre) - (control_post - control_pre)` to 1e-10

#### Scenario: No pre-trend in a clean design
- **WHEN** `event_study` runs on data simulated with parallel trends
- **THEN** no lead coefficient SHALL differ from zero at the 5% level

#### Scenario: RD recovers the jump
- **WHEN** `rd_sharp` runs on data simulated with a jump of 2.0 at the cutoff
- **THEN** the estimate SHALL be within three standard errors of 2.0

### Requirement: ARIMA and VECM

The package SHALL fit ARIMA and vector error-correction models.

#### Scenario: ARIMA parity
- **WHEN** `fit_arima` fits ARIMA(1,0,1) on the fixture series
- **THEN** its coefficients SHALL match a direct statsmodels fit to 1e-8

#### Scenario: VECM recovers the cointegrating vector
- **WHEN** `fit_vecm` runs on two simulated series cointegrated with vector `(1, -2)`
- **THEN** the normalized estimate SHALL be within 0.1 of `-2`

### Requirement: VAR additions keep existing results

The package SHALL add Granger causality, sign-restricted identification, long-run impact and a
stability report to `core/svar` without changing any existing result.

#### Scenario: Granger test size
- **WHEN** `granger` runs on 500 simulations with no causal link
- **THEN** it SHALL reject at the 5% level in between 3% and 8% of them

#### Scenario: Sign restrictions hold in every accepted draw
- **WHEN** `sign_restrictions` returns accepted rotations
- **THEN** every accepted impulse response SHALL satisfy every declared sign at every restricted horizon

#### Scenario: Replication suite is unchanged
- **WHEN** `csuf-fullerton replicate --suite fast` runs after the merge
- **THEN** every case SHALL pass with the tolerances it had before
