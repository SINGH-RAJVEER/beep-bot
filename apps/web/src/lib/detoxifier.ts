import { AutoModelForSeq2SeqLM, AutoTokenizer, env, Tensor } from "@huggingface/transformers";
import * as ort from "onnxruntime-web";

type EuphemismDictionary = Record<string, string[]>;
type Runtime = "wasm" | "webgpu";

const modelIds: Record<Runtime, string> = {
	webgpu: "beepbot",
	wasm: "beepbot-wasm",
};

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = "/models/";
// Do not retain model responses in the Cache API. This ensures a Git LFS pointer
// fetched before `git lfs pull` cannot be reused as an ONNX model.
env.useBrowserCache = false;
ort.env.wasm.proxy = false;

function escapeRegex(value: string) {
	return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function createPostprocessor(dictionary: EuphemismDictionary) {
	const keys = Object.keys(dictionary).sort((left, right) => right.length - left.length);
	const pattern = new RegExp(`\\b(${keys.map(escapeRegex).join("|")})\\b`, "gi");

	return (text: string) =>
		text.replace(pattern, (original) => {
			const replacement = dictionary[original.toLowerCase()]?.[0];
			if (!replacement) return original;
			if (original === original.toUpperCase()) return replacement.toUpperCase();
			if (original[0] === original[0].toUpperCase()) {
				return `${replacement[0].toUpperCase()}${replacement.slice(1)}`;
			}
			return replacement;
		});
}

async function loadModelForRuntime(runtime: Runtime) {
	const modelId = modelIds[runtime];
	const [tokenizer, model, dictionaryResponse] = await Promise.all([
		AutoTokenizer.from_pretrained(modelId),
		AutoModelForSeq2SeqLM.from_pretrained(modelId, {
			device: runtime,
			dtype: runtime === "webgpu" ? "fp16" : "fp32",
		}),
		fetch(`/models/${modelId}/euphemism_dict.json`),
	]);

	if (!dictionaryResponse.ok) {
		throw new Error("Unable to load the Beep Bot safety dictionary.");
	}

	const dictionary = (await dictionaryResponse.json()) as EuphemismDictionary;
	return { model, postprocess: createPostprocessor(dictionary), runtime, tokenizer };
}

async function loadModel() {
	if (navigator.gpu) {
		try {
			return await loadModelForRuntime("webgpu");
		} catch (error) {
			console.warn("WebGPU model unavailable; falling back to the WASM runtime.", error);
		}
	}

	return loadModelForRuntime("wasm");
}

let modelPromise: ReturnType<typeof loadModel> | undefined;

export function preloadDetoxifier() {
	modelPromise ??= loadModel();
	return modelPromise;
}

async function runDetoxifier(
	{ model, postprocess, tokenizer }: Awaited<ReturnType<typeof loadModel>>,
	text: string,
) {
	const inputs = await tokenizer(text, { max_length: 128, truncation: true });
	const output = await model.generate({
		...inputs,
		max_new_tokens: 128,
		num_beams: 4,
		no_repeat_ngram_size: 3,
	});
	const tokenIds = output instanceof Tensor ? output : (output as { sequences: Tensor }).sequences;
	const [rawOutput] = tokenizer.batch_decode(tokenIds, { skip_special_tokens: true });
	return postprocess(rawOutput);
}

export async function detoxify(text: string) {
	const loadedModel = await preloadDetoxifier();
	try {
		return await runDetoxifier(loadedModel, text);
	} catch (error) {
		if (loadedModel.runtime !== "webgpu") throw error;
		console.warn("WebGPU inference failed; retrying with the WASM runtime.", error);
		modelPromise = loadModelForRuntime("wasm");
		return runDetoxifier(await modelPromise, text);
	}
}
