import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from cycler import cycler
plt.rcParams["axes.prop_cycle"] = cycler(color=plt.cm.tab20.colors)

class FinancialBase:
    url = 'https://hilpisch.com/nov25eod.csv'

    def __init__(self, symbols=None):
        self.symbols = symbols
        self.retrieve_dataset()
        self.prepare_dataset()

    def retrieve_dataset(self):
        self.raw = pd.read_csv(self.url, index_col=0, parse_dates=True).sort_index()

    def prepare_dataset(self):
        if self.symbols is None:
            self.data = self.raw.copy()
            self.symbols = list(self.data.columns)
        else:
            self.symbols = list(self.symbols)
            self.data = self.raw[self.symbols].copy()

        # ensure sorted index
        self.data = self.data.sort_index()

        # align to business days (optional but recommended)
        self.data = self.data.asfreq("B")

        # forward-fill missing prices (optionally add limit=5 to avoid long fills)
        self.data = self.data.ffill(limit=1)

        self.noa = len(self.symbols)
        self.rets = np.log(self.data / self.data.shift(1)).dropna()


    #plotting ----------
    def plot_prices(self, assets=None):
        if assets is None:
            assets = self.symbols
        self.data[assets].plot()

    def plot_cum_returns(self, assets=None):
        if assets is None:
            assets = self.symbols
        cum_growth = np.exp(self.rets[assets].cumsum())
        cum_growth.plot(title='Normalized Cumulative Returns (start = 1)')

    # slicing (for rolling windows) ----------
    def slice_prices(self, start=None, end=None, assets=None):
        """
        Returns a price DataFrame sliced by date, optionally restricted to assets.
        start/end can be strings ('2022-01-01') or Timestamps.
        """
        px = self.data if assets is None else self.data[list(assets)]
        return px.loc[start:end]

    def slice_logrets(self, start=None, end=None, assets=None):
        """
        Returns a log-return DataFrame sliced by date.
        """
        r = self.rets if assets is None else self.rets[list(assets)]
        return r.loc[start:end]

    def slice_simplerets(self, start=None, end=None, assets=None):
        """
        Converts log returns to simple returns for the sliced window.
        Simple returns are needed for weight drift (buy-and-hold between rebalances).
        """
        lr = self.slice_logrets(start=start, end=end, assets=assets)
        return np.exp(lr) - 1.0

    # resampling helpers ----------
    def resample_prices(self, freq="W-FRI"):
        """
        Resamples prices to period-end prices (e.g., weekly Friday close).
        """
        return self.data.resample(freq).last()

    def resample_logrets(self, freq="W-FRI"):
        """
        Log returns aggregate additively within a period.
        """
        return self.rets.resample(freq).sum()

    def resample_simplerets(self, freq="W-FRI"):
        """
        Simple returns compound multiplicatively within a period.
        """
        s = np.exp(self.rets) - 1.0
        return (1.0 + s).resample(freq).prod() - 1.0

    # convenience: get end-of-period rebalance dates ----------
    def rebalance_dates(self, freq="W-FRI", start=None, end=None):
        """
        Returns the available rebalance dates aligned to your data index.
        """
        idx = self.data.index
        if start is not None or end is not None:
            idx = idx[(idx >= (pd.Timestamp(start) if start else idx.min())) &
                      (idx <= (pd.Timestamp(end) if end else idx.max()))]
        # Align to period ends present in your dataset
        return pd.DatetimeIndex(idx).to_series().resample(freq).last().dropna().index


class MVPPortfolio(FinancialBase):
    def __init__(self, symbols=None, weights=None):
        # Let FinancialBase set up the universe, data, rets, symbols, noa
        super().__init__(symbols=symbols)

        # weights setup
        if weights is None:
            self.weights = np.ones(self.noa, dtype=float) / self.noa
        else:
            w = np.asarray(weights, dtype=float)

            if w.ndim != 1:
                raise ValueError("Weights must be a 1D array-like.")
            if len(w) != self.noa:
                raise ValueError("Weights length must match number of assets.")
            if np.any(w < 0):
                raise ValueError("Long only portfolio, no short selling.")
            if not np.isclose(w.sum(), 1.0):
                raise ValueError("Portfolio must be fully invested and sum to 100%.")

            self.weights = w

    # portfolio metrics (in-sample; uses log returns) ---
    def portfolio_return(self, weights=None, days=252):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)
        mu = self.rets.mean().to_numpy()  # daily mean log returns
        return float(np.dot(mu, w) * days)

    def portfolio_volatility(self, weights=None, days=252):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)
        cov = self.rets.cov().to_numpy() * days
        return float(np.sqrt(np.dot(w, np.dot(cov, w))))

    def sharpe(self, weights=None, rf=0.0, days=252):
        r = self.portfolio_return(weights=weights, days=days)
        v = self.portfolio_volatility(weights=weights, days=days)
        return (r - rf) / v

    def negative_sharpe(self, weights=None, rf=0.0, days=252):
        return -self.sharpe(weights=weights, rf=rf, days=days)

    # bounds / constraints ---
    def _bounds(self, bounds=None):
        if bounds is None:
            return [(0.0, 1.0)] * self.noa
        if len(bounds) == 1:
            return bounds * self.noa
        if len(bounds) != self.noa:
            raise ValueError("Bounds must be length 1 or length noa.")
        return bounds

    def _constraints(self, extra=None):
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        if extra is not None:
            cons.extend(extra)
        return cons
        # other constraints
        # max port vol: {'type': 'ineq', 'fun': lambda w: 0.15 - self.portfolio_volatility(w)}
        # min exp. return: {'type': 'ineq', 'fun': lambda w: self.portfolio_return(w) - 0.10}
        # example usage
        # extra_cons = [{'type': 'ineq', 'fun': lambda w: 0.15 - self.portfolio_volatility(w)}]

    def _is_feasible(self, w, bounds=None, extra_constraints=None, tol=1e-10):
        w = np.asarray(w, dtype=float)
        # sum-to-one
        if not np.isclose(w.sum(), 1.0, atol=tol):
            return False
        #bounds
        bnds = self._bounds(bounds)
        lb = np.array([b[0] for b in bnds], dtype=float)
        ub = np.array([b[1] for b in bnds], dtype=float)

        if np.any(w < lb - tol) or np.any(w > ub + tol):
            return False
        # extra constraints
        if extra_constraints is not None:
            for c in extra_constraints:
                val = c['fun'](w)
                if c['type'] == 'eq':
                    if not np.isclose(val, 0.0, atol=1e-8):
                        return False
                elif c['type'] == 'ineq':
                    if val < -1e-12:
                        return False
                else:
                    raise ValueError(f"Unknown constraint type: {c['type']}")
        return True

    # results packaging ---
    def get_results(self, weights=None, rf=0.0, days=252, decimals=4):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)

        return {
            "Weights": pd.Series(np.round(w, decimals), index=self.symbols, name="Weight"),
            "Return": float(round(self.portfolio_return(weights=w, days=days), decimals)),
            "Volatility": float(round(self.portfolio_volatility(weights=w, days=days), decimals)),
            "Sharpe": float(round(self.sharpe(weights=w, rf=rf, days=days), decimals)),
        }

    # simulation (supports fixed bounds like (0.05, 0.05)) ---
    def simulate_portfolios(self, runs=5000, bounds=None, extra_constraints=None, days=252,
                            max_draws=2_000_000):
        bnds = self._bounds(bounds)
        lb = np.array([b[0] for b in bnds], dtype=float)
        ub = np.array([b[1] for b in bnds], dtype=float)

        # Identify fixed-weight assets (lb == ub)
        fixed = np.isclose(lb, ub)
        free = ~fixed

        # feasibility guard
        if lb.sum() > 1 + 1e-12 or ub.sum() < 1 - 1e-12:
            raise ValueError(f"Infeasible bounds: sum(lb)={lb.sum():.4f}, sum(ub)={ub.sum():.4f}")

        budget = 1.0 - lb[fixed].sum()
        if budget < -1e-12:
            raise ValueError("Infeasible: fixed weights already exceed 1.0")

        W = []
        draws = 0

        while len(W) < runs and draws < max_draws:
            draws += 1

            w = np.zeros(self.noa, dtype=float)
            w[fixed] = lb[fixed]

            # Sample remaining budget across free assets
            if free.any():
                z = np.random.dirichlet(np.ones(free.sum()))
                w_free = budget * z

                # enforce lower bounds and renormalize remaining budget
                w_free = np.maximum(w_free, lb[free])
                w_free = w_free / w_free.sum() * budget
                w[free] = w_free

            # Check bounds + extra constraints
            if self._is_feasible(w, bounds=bnds, extra_constraints=extra_constraints):
                W.append(w)

        if len(W) < runs:
            raise ValueError(
                f"Could only generate {len(W)} feasible portfolios out of requested {runs}. "
                "Constraints/bounds may be too tight."
            )

        W = np.array(W)
        mv = np.zeros((runs, 3), dtype=float)

        for i, w in enumerate(W):
            mv[i, 0] = self.portfolio_volatility(weights=w, days=days)
            mv[i, 1] = self.portfolio_return(weights=w, days=days)
            mv[i, 2] = self.sharpe(weights=w, days=days)

        self.sim_weights = W
        self.results = mv
        return mv

    # optimizers ---
    def min_vol_portfolio(self, bounds=None, extra_constraints=None, days=252, rf=0.0):
        x0 = self.weights.copy()

        opt = minimize(
            fun=lambda w: self.portfolio_volatility(weights=w, days=days),
            x0=x0,
            bounds=self._bounds(bounds),
            constraints=self._constraints(extra=extra_constraints),
        )

        self.min_vol_weights = opt['x']
        self.min_vol = self.get_results(weights=self.min_vol_weights, rf=rf, days=days)
        return self.min_vol

    def max_sharpe_portfolio(self, bounds=None, extra_constraints=None, days=252, rf=0.0):
        x0 = self.weights.copy()

        opt = minimize(
            fun=lambda w: self.negative_sharpe(weights=w, rf=rf, days=days),
            x0=x0,
            bounds=self._bounds(bounds),
            constraints=self._constraints(extra=extra_constraints),
        )

        self.max_sharpe_weights = opt['x']
        self.max_sharpe = self.get_results(weights=self.max_sharpe_weights, rf=rf, days=days)
        return self.max_sharpe

    # plotting ---
    def plot_results(self):
        if not hasattr(self, "results"):
            raise ValueError("No results found. Run simulate_portfolios() first.")

        plt.figure(figsize=(10, 6))
        plt.scatter(self.results[:, 0], self.results[:, 1])

        if hasattr(self, "min_vol"):
            plt.scatter(self.min_vol["Volatility"], self.min_vol["Return"], marker="X", s=120)
            plt.annotate("Min Vol", (self.min_vol["Volatility"], self.min_vol["Return"]))

        if hasattr(self, "max_sharpe"):
            plt.scatter(self.max_sharpe["Volatility"], self.max_sharpe["Return"], marker="X", s=120)
            plt.annotate("Max Sharpe", (self.max_sharpe["Volatility"], self.max_sharpe["Return"]))

        plt.scatter(self.results[:, 0], self.results[:, 1], c=self.results[:, 2], cmap="viridis")
        plt.colorbar(label="Sharpe")

        plt.xlabel("Volatility (annualized)")
        plt.ylabel("Return (annualized)")
        plt.title("Portfolio Simulation")
        plt.show()

        
class ResampledBase:
    """
    Base-like object that feeds RollingBT with resampled data.

    Allows switching estimation frequency (weekly, monthly, quarterly, etc.)
    while keeping the same RollingBT logic.

    Example freq:
        "W-FRI"  -> weekly
        "BM"     -> business month end
        "BQ"     -> business quarter end
        "A"      -> annual
    """

    def __init__(self, base: FinancialBase, freq="W-FRI", symbols=None):
        self.freq = freq

        self.symbols = list(symbols) if symbols is not None else list(base.symbols)
        self.noa = len(self.symbols)

        # resample prices ---
        prices = base.resample_prices(freq=freq)[self.symbols]

        # drop rows where all assets missing
        prices = prices.dropna(how="all")

        # forward fill small gaps (optional but practical)
        prices = prices.ffill()

        self.data = prices

        # log returns at chosen frequency ---
        self.rets = np.log(self.data / self.data.shift(1)).dropna()

    def slice_logrets(self, start=None, end=None, assets=None):
        r = self.rets if assets is None else self.rets[list(assets)]
        return r.loc[start:end]        
        

class MVPPortfolioWindow:
    """
    MVP optimizer on a provided returns window (log returns DataFrame).
    No data loading. Intended for RollingBT.
    """
    def __init__(self, rets_window: pd.DataFrame, weights=None):
        self.rets = rets_window.dropna()
        self.symbols = list(self.rets.columns)
        self.noa = len(self.symbols)

        if self.noa == 0 or len(self.rets) == 0:
            raise ValueError("Empty returns window provided.")

        if weights is None:
            self.weights = np.ones(self.noa, dtype=float) / self.noa
        else:
            w = np.asarray(weights, dtype=float)
            if w.ndim != 1 or len(w) != self.noa:
                raise ValueError("Weights must be 1D and match number of assets.")
            if np.any(w < 0) or (not np.isclose(w.sum(), 1.0)):
                raise ValueError("Weights must be long-only and sum to 1.")
            self.weights = w

    def portfolio_return(self, weights=None, periods_per_year=252):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)
        mu = self.rets.mean().to_numpy()
        return float(np.dot(mu, w) * periods_per_year)

    def portfolio_volatility(self, weights=None, periods_per_year=252):
        w = self.weights if weights is None else np.asarray(weights, dtype=float)
        cov = self.rets.cov().to_numpy() * periods_per_year
        return float(np.sqrt(np.dot(w, np.dot(cov, w))))

    def sharpe(self, weights=None, rf=0.0, periods_per_year=252):
        r = self.portfolio_return(weights=weights, periods_per_year=periods_per_year)
        v = self.portfolio_volatility(weights=weights, periods_per_year=periods_per_year)
        return (r - rf) / v

    def negative_sharpe(self, weights=None, rf=0.0, periods_per_year=252):
        return -self.sharpe(weights=weights, rf=rf, periods_per_year=periods_per_year)

    def _bounds(self, bounds=None):
        if bounds is None:
            return [(0.0, 1.0)] * self.noa
        if len(bounds) == 1:
            return bounds * self.noa
        if len(bounds) != self.noa:
            raise ValueError("Bounds must be length 1 or length noa.")
        return bounds

    def _constraints(self, extra=None):
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
        if extra is not None:
            cons.extend(extra)
        return cons

    def min_vol_weights(self, bounds=None, extra_constraints=None, periods_per_year=252):
        x0 = self.weights.copy()
        res = minimize(
            fun=lambda w: self.portfolio_volatility(weights=w, periods_per_year=periods_per_year),
            x0=x0,
            bounds=self._bounds(bounds),
            constraints=self._constraints(extra=extra_constraints)
        )
        return res.x

    def max_sharpe_weights(self, bounds=None, extra_constraints=None, rf=0.0, periods_per_year=252):
        x0 = self.weights.copy()
        res = minimize(
            fun=lambda w: self.negative_sharpe(weights=w, rf=rf, periods_per_year=periods_per_year),
            x0=x0,
            bounds=self._bounds(bounds),
            constraints=self._constraints(extra=extra_constraints)
        )
        return res.x



class RollingBT:
    """
    Walk-forward rolling backtest with:
    - in-sample window optimization (log returns)
    - out-of-sample evaluation on next holding period (simple returns)
    - weights drift (buy-and-hold) between rebalance dates if drift=True

    Semantics:
    - start/end define the OOS reporting window.
    - The first optimization at/near start uses lookback trading days *before* start
      (via warmup_start computed from the first rebalance date in [start,end]).
    """

    def __init__(
        self,
        base: FinancialBase,
        symbols=None,
        lookback=252,
        rebalance_freq="W-FRI",
        periods_per_year=252,
        rf=0.0,
        drift=True,
    ):
        self.base = base
        self.symbols = list(symbols) if symbols is not None else list(base.symbols)
        self.lookback = int(lookback)
        self.rebalance_freq = rebalance_freq
        self.periods_per_year = int(periods_per_year)
        self.rf = float(rf)
        self.drift = bool(drift)

    @staticmethod
    def _align_bounds(bounds_in, n_assets):
        if bounds_in is None:
            return None
        if len(bounds_in) == 1:
            return bounds_in
        if len(bounds_in) != n_assets:
            raise ValueError("Bounds length must match number of symbols.")
        return bounds_in

    @staticmethod
    def _bounds_feasible(bounds_aligned, n_assets, tol=1e-12):
        if bounds_aligned is None:
            return True
        if len(bounds_aligned) == 1:
            lb_sum = bounds_aligned[0][0] * n_assets
            ub_sum = bounds_aligned[0][1] * n_assets
        else:
            lb_sum = sum(b[0] for b in bounds_aligned)
            ub_sum = sum(b[1] for b in bounds_aligned)
        return (lb_sum <= 1.0 + tol) and (ub_sum >= 1.0 - tol)

    def run(
        self,
        objective="max_sharpe",
        bounds=None,
        extra_constraints=None,
        start=None,
        end=None,
        debug_first=False,
    ):
        if start is None or end is None:
            raise ValueError("start and end must be provided.")

        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        if end <= start:
            raise ValueError("end must be after start.")

        # 1) Load returns up to end so we have history before start
        rets_hist = self.base.slice_logrets(start=None, end=end, assets=self.symbols)
        if len(rets_hist) == 0:
            raise ValueError("No returns available up to end for selected symbols.")

        idx_all = rets_hist.index

        # 2) Build rebalance dates ONLY within [start, end] from the full trading index
        rebals = (
            idx_all.to_series()
            .loc[start:end]
            .resample(self.rebalance_freq)
            .last()
            .dropna()
            .index
            .to_list()
        )
        if len(rebals) < 2:
            raise ValueError("Not enough rebalance dates in the selected range.")

        # 3) Compute warmup_start so first rebalance has lookback history
        first_reb = pd.Timestamp(rebals[0])
        end_loc_first = idx_all.searchsorted(first_reb, side="right") - 1
        start_loc_first = end_loc_first - self.lookback + 1
        if start_loc_first < 0:
            raise ValueError(
                f"Not enough history to support lookback={self.lookback} by first rebalance {first_reb.date()}."
            )
        warmup_start = idx_all[start_loc_first]

        # 4) Slice returns from warmup_start to end
        rets_all = self.base.slice_logrets(start=warmup_start, end=end, assets=self.symbols)

        # IMPORTANT: if you want strict no-NaN windows, do it here:
        # We'll drop rows where ANY asset is NaN to keep windows consistent.
        # If you prefer to skip instead of drop, comment out the next two lines
        # and use a per-window NaN guard below.
        rets_all = rets_all.dropna(how="any")

        simp_all = np.expm1(rets_all)  # simple returns
        idx = rets_all.index

        # 5) Bounds alignment + feasibility precheck
        bounds_aligned = self._align_bounds(bounds, n_assets=len(self.symbols))
        if not self._bounds_feasible(bounds_aligned, n_assets=len(self.symbols)):
            # compute exact sums for a better error message
            if len(bounds_aligned) == 1:
                lb_sum = bounds_aligned[0][0] * len(self.symbols)
                ub_sum = bounds_aligned[0][1] * len(self.symbols)
            else:
                lb_sum = sum(b[0] for b in bounds_aligned)
                ub_sum = sum(b[1] for b in bounds_aligned)
            raise ValueError(f"Infeasible bounds: sum(lb)={lb_sum:.4f}, sum(ub)={ub_sum:.4f}")

        # storage
        weights_target = []
        weights_daily = []
        oos_simple_returns = []
        insample_metrics = []

        printed_first = False

        for k in range(len(rebals) - 1):
            t_reb = pd.Timestamp(rebals[k])
            t_next = pd.Timestamp(rebals[k + 1])

            # align rebalance date to available returns index (<= t_reb)
            end_loc = idx.searchsorted(t_reb, side="right") - 1
            if end_loc < 0:
                continue

            start_loc = end_loc - self.lookback + 1
            if start_loc < 0:
                continue

            t_reb_eff = idx[end_loc]
            rets_win = rets_all.iloc[start_loc:end_loc + 1]

            # strict enforcement: exact lookback window size
            if len(rets_win) != self.lookback:
                continue

            # If you didn't dropna globally above, enforce NaN-free windows here:
            if rets_win.isna().any().any():
                continue

            if debug_first and not printed_first:
                print("First rebalance:", t_reb, "effective:", t_reb_eff)
                print("Window start/end:", rets_win.index[0], rets_win.index[-1], "len:", len(rets_win))
                printed_first = True

            # optimize ---
            model = MVPPortfolioWindow(rets_window=rets_win)

            if objective == "min_vol":
                w_star = model.min_vol_weights(
                    bounds=bounds_aligned,
                    extra_constraints=extra_constraints,
                    periods_per_year=self.periods_per_year,
                )
            elif objective == "max_sharpe":
                w_star = model.max_sharpe_weights(
                    bounds=bounds_aligned,
                    extra_constraints=extra_constraints,
                    rf=self.rf,
                    periods_per_year=self.periods_per_year,
                )
            else:
                raise ValueError("objective must be 'min_vol' or 'max_sharpe'")

            w_star = np.asarray(w_star, dtype=float)

            # store in-sample metrics and target weights at rebalance effective date
            insample_metrics.append({
                "RebalanceDate": t_reb_eff,
                "Objective": objective,
                "IS_Return": model.portfolio_return(weights=w_star, periods_per_year=self.periods_per_year),
                "IS_Vol": model.portfolio_volatility(weights=w_star, periods_per_year=self.periods_per_year),
                "IS_Sharpe": model.sharpe(weights=w_star, rf=self.rf, periods_per_year=self.periods_per_year),
            })
            weights_target.append(pd.Series(w_star, index=self.symbols, name=t_reb_eff))

            # out-of-sample holding period: (t_reb_eff, t_next] ---
            hold = simp_all.loc[t_reb_eff:t_next].iloc[1:]  # exclude rebalance day
            # restrict reporting to [start, end]
            hold = hold.loc[start:end]
            if len(hold) == 0:
                continue

            w_t = w_star.copy()

            for dt, r_vec in hold.iterrows():
                r = r_vec.to_numpy(dtype=float)

                rp = float(np.dot(w_t, r))
                oos_simple_returns.append((dt, rp))

                weights_daily.append(pd.Series(w_t.copy(), index=self.symbols, name=dt))

                if self.drift:
                    gross = 1.0 + r
                    denom = float(np.dot(w_t, gross))
                    if denom > 0:
                        w_t = (w_t * gross) / denom

        # hard guards
        if len(weights_target) == 0:
            raise ValueError(
                "Backtest produced no target weights. "
                "Common causes: lookback too large, date range too short, or missing data causing skips."
            )
        if len(oos_simple_returns) == 0:
            raise ValueError(
                "Backtest produced no out-of-sample returns. "
                "Common causes: holding windows empty or skipped due to alignment/NaNs."
            )

        self.warmup_start = pd.Timestamp(warmup_start)
        self.weights_target = pd.DataFrame(weights_target)
        self.weights_daily = pd.DataFrame(weights_daily)

        oos = pd.Series(
            data=[x[1] for x in oos_simple_returns],
            index=pd.DatetimeIndex([x[0] for x in oos_simple_returns]),
            name="OOS_simple_return",
        ).sort_index()

        self.oos_returns = oos
        self.equity = (1.0 + oos).cumprod()
        self.cum_return = float(self.equity.iloc[-1] - 1.0) if len(self.equity) else np.nan
        self.insample_metrics = pd.DataFrame(insample_metrics).set_index("RebalanceDate") if insample_metrics else pd.DataFrame()

        return {
            "warmup_start": self.warmup_start,
            "weights_target": self.weights_target,
            "weights_daily": self.weights_daily,
            "oos_returns": self.oos_returns,
            "equity": self.equity,
            "insample_metrics": self.insample_metrics,
        }


