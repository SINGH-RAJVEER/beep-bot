import { AutoModelForSeq2SeqLM, AutoTokenizer, env, Tensor } from "@huggingface/transformers";
import * as ort from "onnxruntime-web";

type EuphemismDictionary = Record<string, string[]>;

const modelId = "beepbot";

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = "/models/";
env.useBrowserCache = true;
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

async function loadModel() {
	if (!navigator.gpu) {
		throw new Error("WebGPU is required to run Beep Bot in this browser.");
	}

	const [tokenizer, model, dictionaryResponse] = await Promise.all([
		AutoTokenizer.from_pretrained(modelId),
		AutoModelForSeq2SeqLM.from_pretrained(modelId, { device: "webgpu" }),
		fetch(`/models/${modelId}/euphemism_dict.json`),
	]);

	if (!dictionaryResponse.ok) {
		throw new Error("Unable to load the Beep Bot safety dictionary.");
	}

	const dictionary = (await dictionaryResponse.json()) as EuphemismDictionary;
	return { model, postprocess: createPostprocessor(dictionary), tokenizer };
}

let modelPromise: ReturnType<typeof loadModel> | undefined;

export function preloadDetoxifier() {
	modelPromise ??= loadModel();
	return modelPromise;
}

export async function detoxify(text: string) {
	const { model, postprocess, tokenizer } = await preloadDetoxifier();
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
