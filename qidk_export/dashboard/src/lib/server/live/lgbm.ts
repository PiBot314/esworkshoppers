// LightGBM text-model evaluator (27 Nov; STATUS items 23/29: grid LightGBM on the board CPU, in the live loop).
// Reads the model file LightGBM itself writes (forecast_2025/models/grid_<h>_lgbm.txt) and predicts in float64,
// following LightGBM's NumericalDecision exactly, so predictions equal lightgbm.Booster.predict (checked by
// scripts/lgbm_parity.ts against Python). ONNX Runtime would use float32 and differ by up to ~6 kW at threshold ties.
// Numerical splits and regression only (all our grid models); anything else is rejected at load.

interface Tree { feat: Int32Array; thr: Float64Array; dt: Uint8Array; left: Int32Array; right: Int32Array; leaf: Float64Array }
export interface LgbmModel { features: string[]; trees: Tree[] }

const K_ZERO = 1e-35; // LightGBM kZeroThreshold

export function parseLgbm(text: string): LgbmModel {
	const lines = text.split('\n');
	const get = (block: string[], key: string) => block.find((l) => l.startsWith(key + '='))?.slice(key.length + 1) ?? '';
	const header = lines.slice(0, lines.findIndex((l) => l.startsWith('Tree=')));
	if (get(header, 'objective').split(' ')[0] !== 'regression') throw new Error('lgbm.ts: only regression models');
	if (get(header, 'num_class') !== '1') throw new Error('lgbm.ts: only single-output models');
	const features = get(header, 'feature_names').split(' ');
	const trees: Tree[] = [];
	for (let i = 0; i < lines.length; i++) {
		if (!lines[i].startsWith('Tree=')) continue;
		let j = i + 1;
		const block: string[] = [];
		while (j < lines.length && lines[j].trim() !== '' && !lines[j].startsWith('Tree=')) block.push(lines[j++]);
		const nums = (k: string) => get(block, k).trim().split(/\s+/).filter(Boolean).map(Number);
		if (Number(get(block, 'num_cat') || 0) !== 0) throw new Error('lgbm.ts: categorical splits not supported');
		const leaf = Float64Array.from(nums('leaf_value'));
		if (leaf.length === 1) { trees.push({ feat: new Int32Array(0), thr: new Float64Array(0), dt: new Uint8Array(0), left: new Int32Array(0), right: new Int32Array(0), leaf }); continue; }
		const dt = Uint8Array.from(nums('decision_type'));
		if (dt.some((d) => d & 1)) throw new Error('lgbm.ts: categorical splits not supported');
		trees.push({
			feat: Int32Array.from(nums('split_feature')), thr: Float64Array.from(nums('threshold')), dt,
			left: Int32Array.from(nums('left_child')), right: Int32Array.from(nums('right_child')), leaf
		});
	}
	if (!trees.length) throw new Error('lgbm.ts: no trees');
	return { features, trees };
}

/** One prediction. `x` in the model's feature order; NaN = missing. */
export function predictLgbm(m: LgbmModel, x: ArrayLike<number>): number {
	let sum = 0;
	for (const t of m.trees) {
		if (t.feat.length === 0) { sum += t.leaf[0]; continue; }
		let node = 0;
		while (node >= 0) {
			let v = x[t.feat[node]];
			const d = t.dt[node], missing = (d >> 2) & 3, defaultLeft = (d & 2) !== 0;
			if (Number.isNaN(v) && missing !== 2) v = 0;
			if ((missing === 1 && Math.abs(v) <= K_ZERO) || (missing === 2 && Number.isNaN(v))) node = defaultLeft ? t.left[node] : t.right[node];
			else node = v <= t.thr[node] ? t.left[node] : t.right[node];
		}
		sum += t.leaf[~node];
	}
	return sum;
}
