#include "server-gravity.h"
#include "server-context.h"

#include "build-info.h"
#include "sampling.h"

#include <algorithm>
#include <vector>

// eval-mode defaults, listed in tools/server/README.md and --help: change = new gravity version
static const int    GRAVITY_SEED        = 0;
static const double GRAVITY_TEMPERATURE = 0.0;
static const int    GRAVITY_TOP_K       = 1;

// no "samplers" in the request: top_k and temperature, plus the stage of each sampling field the request sets,
// in upstream's default order, so no field the request sets is dropped
struct gravity_stage {
    common_sampler_type        type;
    std::vector<const char *>  keys; // empty: always in the chain
};
static const gravity_stage GRAVITY_STAGES[] = {
    { COMMON_SAMPLER_TYPE_PENALTIES,   { "repeat_penalty", "presence_penalty", "frequency_penalty" } },
    { COMMON_SAMPLER_TYPE_DRY,         { "dry_multiplier" } },
    { COMMON_SAMPLER_TYPE_TOP_N_SIGMA, { "top_n_sigma" } },
    { COMMON_SAMPLER_TYPE_TOP_K,       {} },
    { COMMON_SAMPLER_TYPE_TYPICAL_P,   { "typical_p" } },
    { COMMON_SAMPLER_TYPE_TOP_P,       { "top_p" } },
    { COMMON_SAMPLER_TYPE_MIN_P,       { "min_p" } },
    { COMMON_SAMPLER_TYPE_XTC,         { "xtc_probability" } },
    { COMMON_SAMPLER_TYPE_TEMPERATURE, {} },
};

void gravity_prepare_params(common_params & params) {
    if (params.eval_mode) {
        if (params.n_parallel > 1 || params.n_cache_reuse > 0 || params.cache_ram_mib != 0 || params.cache_idle_slots) {
            SRV_WRN("--eval-mode overrides n_parallel = %d, n_cache_reuse = %d, cache_ram = %d MiB, cache_idle_slots = %d to 1, 0, 0, 0\n",
                    params.n_parallel, params.n_cache_reuse, params.cache_ram_mib, params.cache_idle_slots);
        }
        params.cache_ram_mib    = 0;
        params.cache_idle_slots = false;
        params.n_parallel    = 1;
        params.n_cache_reuse = 0;
        params.cache_prompt  = false;
        params.cont_batching = false;
        params.lora_init_without_apply = true;
    }
    if (params.lora_init_without_apply) {
        for (auto & lora : params.lora_adapters) {
            lora.scale = 0.0f;
        }
    }
}

static bool is_absent(const json & body, const char * key) {
    return !body.contains(key) || body.at(key).is_null();
}

static json gravity_samplers(const json & body) {
    json samplers = json::array();
    for (const gravity_stage & st : GRAVITY_STAGES) {
        if (st.keys.empty() || std::any_of(st.keys.begin(), st.keys.end(), [&](const char * k) { return !is_absent(body, k); })) {
            samplers.push_back(common_sampler_type_to_str(st.type));
        }
    }
    return samplers;
}

static bool gravity_covers(server_task_type type, task_response_type res_type) {
    return type == SERVER_TASK_TYPE_COMPLETION &&
           (res_type == TASK_RESPONSE_TYPE_NONE || res_type == TASK_RESPONSE_TYPE_OAI_CMPL || res_type == TASK_RESPONSE_TYPE_OAI_CHAT);
}

gravity_fill gravity_fill_request(const common_params & params, const json & data, server_task_type type, task_response_type res_type, int slot_n_ctx) {
    gravity_fill gf;
    if (!params.eval_mode || !data.is_object() || !gravity_covers(type, res_type)) {
        return gf;
    }
    gf.body = data;
    auto fill = [&](const char * key, const json & value) {
        if (is_absent(gf.body, key)) {
            gf.body[key] = value;
            gf.filled.push_back(key);
        }
    };
    fill("seed",        GRAVITY_SEED);
    fill("temperature", GRAVITY_TEMPERATURE);
    fill("samplers",    gravity_samplers(data));
    fill("top_k",       GRAVITY_TOP_K);
    // OpenAI / vLLM semantics: presence and frequency penalties count every generated token, not the last 64
    // (the prompt never counts in eval mode, see server_slot::init_sampler)
    const auto & pen = GRAVITY_STAGES[0].keys; // the penalties stage
    if (std::any_of(pen.begin(), pen.end(), [&](const char * k) { return !is_absent(data, k); })) {
        fill("repeat_last_n", slot_n_ctx);
    }

    // an empty list means "global config" for the server, treat it as absent
    const bool lora_empty = gf.body.contains("lora") && gf.body.at("lora").is_array() && gf.body.at("lora").empty();
    if (!params.lora_adapters.empty() && (is_absent(gf.body, "lora") || lora_empty)) {
        json lora = json::array();
        for (size_t i = 0; i < params.lora_adapters.size(); i++) {
            lora.push_back({ {"id", i}, {"scale", 0.0} });
        }
        gf.body["lora"] = lora;
        gf.filled.push_back("lora");
    }

    // non-bool values go on to the schema, which returns its own error
    if (gf.body.contains("cache_prompt") && gf.body["cache_prompt"].is_boolean() && gf.body["cache_prompt"].get<bool>()) {
        gf.body["cache_prompt"] = false;
        gf.overridden.push_back("cache_prompt");
    }
    return gf;
}

static json pin_or_null(const std::string & pin) {
    return pin.empty() ? json(nullptr) : json(pin);
}

static json devices_available(const common_params & params) {
    json names = json::array();
    if (params.devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            names.push_back(ggml_backend_dev_name(ggml_backend_dev_get(i)));
        }
    }
    for (auto * dev : params.devices) {
        if (dev) {
            names.push_back(ggml_backend_dev_name(dev));
        }
    }
    return names;
}

// "devices_used": each device name once, layers in order then the output layer; "device_info": ggml description and total memory per used device; "layers_on_device": layer count per name (output layer not counted)
json gravity_devices_used(const llama_model * model) {
    json used = json::array();
    json layers = json::object();
    for (int32_t il = 0; il < llama_model_n_layer(model); il++) {
        const char * name = llama_model_layer_device(model, il);
        if (!name) {
            continue;
        }
        if (!layers.contains(name)) {
            used.push_back(name);
            layers[name] = 0;
        }
        layers[name] = layers[name].get<int>() + 1;
    }
    const char * out = llama_model_layer_device(model, -1);
    if (out && !layers.contains(out)) {
        used.push_back(out);
    }
    json info = json::array();
    for (const auto & name : used) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.get<std::string>().c_str());
        size_t mem_free = 0, mem_total = 0;
        if (dev) {
            ggml_backend_dev_memory(dev, &mem_free, &mem_total);
        }
        info.push_back({
            {"name",             name},
            {"description",      dev ? json(ggml_backend_dev_description(dev)) : json(nullptr)},
            {"memory_total_mib", mem_total / (1024 * 1024)},
        });
    }
    return { {"devices_used", used}, {"device_info", info}, {"layers_on_device", layers}, {"output_device", out ? json(out) : json(nullptr)} };
}

static json lora_json(const common_params & params, size_t i, float scale) {
    return {
        {"id",     i},
        {"scale",  scale},
        {"sha256", pin_or_null(i < params.lora_sha256.size() ? params.lora_sha256[i] : "")},
    };
}

json gravity_props(const common_params & params, const json & devices) {
    json lora = json::array();
    for (size_t i = 0; i < params.lora_adapters.size(); i++) {
        lora.push_back(lora_json(params, i, params.lora_adapters[i].scale));
    }
    json g = {
        {"eval_mode",    params.eval_mode},
        {"version",      GRAVITY_VERSION},
        {"build",        std::string(llama_build_info())},
        {"devices_available", devices_available(params)},
        {"model_sha256", pin_or_null(params.model_sha256)},
        {"lora",         lora},
    };
    for (auto it = devices.begin(); it != devices.end(); ++it) {
        g[it.key()] = it.value();
    }
    return g;
}

json gravity_provenance(const common_params & params, const json & devices, const task_params & tp, const gravity_fill & gf) {
    // outside eval mode responses stay exactly upstream's (clients may filter with response_fields); /props still has the object
    if (!params.eval_mode) {
        return json();
    }
    json g = gravity_props(params, devices);
    g.erase("lora");
    json samplers = json::array();
    for (auto s : tp.sampling.samplers) {
        samplers.push_back(common_sampler_type_to_str(s));
    }
    g["seed"]        = tp.sampling.seed;
    g["temperature"] = tp.sampling.temp;
    g["samplers"]    = samplers;
    g["repeat_last_n"] = tp.sampling.penalty_last_n;
    g["penalty_scope"] = "generated"; // penalties and DRY see only the reply's tokens, never the prompt
    g["filled"]      = gf.filled;
    g["overridden"]  = gf.overridden;
    return g;
}

void gravity_set_lora(json & gravity, const common_params & params, const std::vector<common_adapter_lora_info> & lora) {
    if (gravity.is_null()) {
        return;
    }
    json arr = json::array();
    for (size_t i = 0; i < lora.size(); i++) {
        arr.push_back(lora_json(params, i, lora[i].scale));
    }
    gravity["lora"] = arr;
}

json gravity_attach(json res, task_response_type res_type, const json & gravity) {
    if (gravity.is_null() || (res_type != TASK_RESPONSE_TYPE_NONE && res_type != TASK_RESPONSE_TYPE_OAI_CMPL && res_type != TASK_RESPONSE_TYPE_OAI_CHAT)) {
        return res;
    }
    json & target = res.is_array() ? res.back() : res;
    target["gravity"] = gravity;
    return res;
}

void gravity_restrict_routes(const common_params & params, server_routes & routes) {
    if (!params.eval_mode) {
        return;
    }
    const server_http_context::handler_t refuse = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 400;
        res->data = safe_json_to_str({
            {"error", {
                {"code", 400},
                {"message", "not available in --eval-mode: use /completion, /completions, /v1/completions or /v1/chat/completions, "
                            "and set adapter scales per request"},
                {"type", "invalid_request_error"},
            }}
        });
        return res;
    };
    for (auto * h : {
            &routes.post_lora_adapters, &routes.post_slots, &routes.post_infill, &routes.post_responses_oai,
            &routes.post_anthropic_messages, &routes.post_embeddings, &routes.post_embeddings_oai, &routes.post_rerank,
            &routes.post_systemone, &routes.post_transcriptions_oai, &routes.post_tts, &routes.post_speech_oai }) {
        *h = refuse;
    }
}
