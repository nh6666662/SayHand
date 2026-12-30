//! What the settings window shows and changes: the accounts, which of them is used, and how the user is heard. Everything else is in the
//! settings file. Keys are kept apart from it, see `key::Safe`, and so is what is known about the user, see `memory`.
use crate::config::{Api, AuthMode, Config, DEEPSEEK, DEEPSEEK_URL, FAST, GPT_LIVE, Lang, OPENAI, OPENAI_URL, Provider, STANDARD, Speed, with_line};
use crate::key::{Key, Safe};
use crate::memory::{self, Memory};
use crate::prompts::{Home, LIVE, read_text, write_text};
use crate::ui::t;
use crate::{chatgpt, keys};
use anyhow::{Context, Result, anyhow};
use reqwest::StatusCode;
use serde_json::{Value, json};
use std::time::Duration;

/// The accounts, as the page of the window calls them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Who {
    DeepSeek,
    /// A ChatGPT plan.
    Plan,
    /// A key for OpenAI's API.
    Api,
}

impl Who {
    pub fn named(s: &str) -> Option<Self> {
        Some(match s {
            "deepseek" => Self::DeepSeek,
            "plan" => Self::Plan,
            "api" => Self::Api,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::DeepSeek => "deepseek",
            Self::Plan => "plan",
            Self::Api => "api",
        }
    }

    fn api(self) -> Api {
        if self == Self::DeepSeek { Api::DeepSeek } else { Api::OpenAi }
    }
}

/// Which accounts there are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Has {
    deepseek: bool,
    plan: bool,
    api: bool,
}

impl Has {
    fn of(cfg: &Config) -> Self {
        let key = |api: &str| cfg.named(api).is_ok_and(|p| cfg.key(&p.key_env).is_ok());
        Self { deepseek: key(DEEPSEEK), plan: chatgpt::signed_in(), api: key(OPENAI) }
    }

    fn has(&self, who: Who) -> bool {
        match who {
            Who::DeepSeek => self.deepseek,
            Who::Plan => self.plan,
            Who::Api => self.api,
        }
    }
}

/// The account this provider needs. One the user has named needs its own key.
fn needs(p: &Provider) -> Who {
    match (p.api, p.auth) {
        (Api::DeepSeek, _) => Who::DeepSeek,
        (Api::OpenAi, AuthMode::Chatgpt) => Who::Plan,
        (Api::OpenAi, AuthMode::ApiKey) => Who::Api,
    }
}

/// Who hears the user when they work on a ChatGPT plan, which does not pay for speech: whoever the settings name, if there is a key for them,
/// otherwise whoever there is a key for.
fn voice(p: &Provider, has: Has) -> Option<Who> {
    if !p.live.is_empty() && has.api {
        return Some(Who::Api);
    }
    let wanted = if p.transcribe.trim().eq_ignore_ascii_case(DEEPSEEK) { Who::DeepSeek } else { Who::Api };
    [wanted, Who::DeepSeek].into_iter().find(|w| has.has(*w))
}

fn fit_to(p: &mut Provider, has: Has) {
    if needs(p) != Who::Plan {
        return;
    }
    let v = voice(p, has);
    if v != Some(Who::Api) {
        p.live.clear();
    }
    if v == Some(Who::DeepSeek) {
        p.transcribe = DEEPSEEK.into();
    }
}

/// Without a key for speech the plan still works, with whatever there is instead.
pub fn fit(cfg: &mut Config) {
    let has = Has::of(cfg);
    fit_to(&mut cfg.provider, has);
}

/// What can be used if this account is gone, the most similar one first.
fn instead(gone: Who, has: Has) -> Option<Who> {
    let order = match gone {
        Who::Plan => [Who::Api, Who::DeepSeek],
        Who::Api => [Who::Plan, Who::DeepSeek],
        Who::DeepSeek => [Who::Plan, Who::Api],
    };
    order.into_iter().find(|w| has.has(*w))
}

/// Lines of the settings file: section, key and value as it is written there.
type Lines = Vec<(String, &'static str, String)>;

fn text(s: &str) -> String {
    Value::from(s).to_string()
}

fn use_it(who: Who) -> Lines {
    let mut l = vec![("model".into(), "provider", text(who.api().name()))];
    if who != Who::DeepSeek {
        l.push(("provider.openai".into(), "auth", text(if who == Who::Plan { "chatgpt" } else { "api_key" })));
    }
    l
}

/// Who writes down what is said to a ChatGPT plan. Only OpenAI has something that listens all the time without a model of DeepSeek beside it.
fn hear_with(who: Who) -> Lines {
    let mut l = vec![("provider.openai".into(), "transcribe", text(who.api().name()))];
    if who != Who::Api {
        l.push(("provider.openai".into(), "live", text("")));
    }
    l
}

/// The variable a key of a provider the user has named is kept in.
fn custom_key_env(name: &str) -> String {
    let own: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' }).collect();
    format!("SAYHAND_{own}_API_KEY")
}

/// A name the settings can hold, as a section and a folder for its prompts, and not one that is already taken.
fn custom_name(name: &str) -> Result<(), String> {
    let bad = name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') || Api::named(name).is_some() || name.eq_ignore_ascii_case(LIVE);
    if bad {
        return Err(t("名称只能含字母、数字、- 和 _，且不能与内置名称相同", "Use only letters, digits, - and _, and not a built-in name").into());
    }
    Ok(())
}

/// Whether the microphone is always open, for every provider there is: whoever changes the model goes on talking as before.
fn talk(always: bool, cfg: &Config) -> Lines {
    let own = Some(cfg.provider.name.as_str()).filter(|n| Api::named(n).is_none());
    let one = |name: &str| {
        let p = cfg.named(name).ok()?;
        let live = match p.api {
            _ if !always => "",
            // whatever the user has written there themselves
            Api::OpenAi if !p.live.is_empty() => &p.live,
            Api::OpenAi => GPT_LIVE,
            Api::DeepSeek => DEEPSEEK,
        };
        Some((format!("provider.{name}"), "live", text(live)))
    };
    [OPENAI, DEEPSEEK].into_iter().chain(own).filter_map(one).collect()
}

/// What was pressed, as lines of the settings. None: there is no such thing.
fn chosen(id: &str, value: &str, cfg: &Config) -> Option<Lines> {
    let line = |section: &str, key: &'static str, value: &str| vec![(section.to_string(), key, text(value))];
    Some(match (id, value) {
        ("use", "gpt") => line("model", "provider", OPENAI),
        ("use", "deepseek") => line("model", "provider", DEEPSEEK),
        ("voice", _) => hear_with(Who::named(value).filter(|w| *w != Who::Plan)?),
        // only OpenAI has two speeds
        ("speed", "fast" | "normal") => line(&format!("provider.{}", gpt(cfg)), "tier", if value == "fast" { FAST } else { STANDARD }),
        ("pointer", "fast" | "slow") => line("mouse", "speed", value),
        ("lang", "zh" | "en") => line("app", "language", value),
        ("mic", _) => line("audio", "microphone", value),
        ("mode", "key" | "open") => talk(value == "open", cfg),
        ("key", _) if keys::to_hold(value).is_some() => line("hotkeys", "talk", value),
        _ => return None,
    })
}

/// The provider that is meant by "GPT": one the user has named counts while it is in use.
fn gpt(cfg: &Config) -> &str {
    if cfg.provider.api == Api::OpenAi { &cfg.provider.name } else { OPENAI }
}

pub struct Accounts(pub Home);

impl Accounts {
    /// The settings as they are. If they cannot be read, the window still opens: it is where they can be reset.
    fn config(&self) -> Config {
        Config::load(&self.0.settings(), None, None).unwrap_or_else(|_| Config::delivered()).beside(&self.0.0)
    }

    /// The key of a custom provider in use, for listing its models from the form when the key is left empty. Use the same lookup as the
    /// program itself: a key saved in the window, an environment variable, or the .env file all count. It stays inside the program and is
    /// never returned to the page.
    pub fn saved_custom_key(&self) -> String {
        let cfg = self.config();
        if Api::named(&cfg.provider.name).is_some() {
            return String::new();
        }
        cfg.key(&cfg.provider.key_env).map(|k| k.as_str().to_string()).unwrap_or_default()
    }

    /// The account in use is there.
    pub fn ready(&self) -> bool {
        let cfg = self.config();
        let own = Api::named(&cfg.provider.name).is_none();
        if own && cfg.provider.auth == AuthMode::ApiKey { cfg.key(&cfg.provider.key_env).is_ok() } else { Has::of(&cfg).has(needs(&cfg.provider)) }
    }

    pub fn apply_proxy(&self) {
        if let Ok(cfg) = Config::load(&self.0.settings(), None, None) {
            crate::proxy::set(cfg.proxy);
        }
    }

    pub fn lang(&self) -> Lang {
        self.config().lang()
    }

    /// As it stands in the settings.
    pub fn microphone(&self) -> String {
        self.config().audio.microphone
    }

    /// Whose model is at work.
    pub fn api(&self) -> Api {
        self.config().provider.api
    }

    /// Everything the page shows. `mics`: the microphones there are.
    pub fn state(&self, mics: &[String]) -> Value {
        let cfg = self.config();
        let has = Has::of(&cfg);
        let openai = cfg.named(OPENAI).unwrap_or_default();
        let account = needs(&openai);
        let gives = |id: &str, name: &str, value: &str, options: [[&str; 2]; 2]| json!({"id": id, "name": name, "value": value, "options": options});
        // what comes of it with the accounts there are
        let mut now = cfg.provider.clone();
        fit_to(&mut now, has);
        let mic = &cfg.audio.microphone;
        // the settings may name only a part of it
        let mic = mics.iter().find(|m| !mic.is_empty() && m.to_lowercase().contains(&mic.to_lowercase())).unwrap_or(mic);
        let mut rows = vec![gives("use", "model", if cfg.provider.api == Api::DeepSeek { "deepseek" } else { "gpt" }, [["gpt", "GPT"], ["deepseek", "DeepSeek"]])];
        if cfg.provider.api == Api::OpenAi {
            rows.push(gives("speed", "speed", if [FAST, "priority"].contains(&cfg.provider.tier.as_str()) { "fast" } else { "normal" }, [["normal", "normal"], ["fast", "quick"]]));
        }
        rows.push(gives("pointer", "pointer", if cfg.mouse.speed == Speed::Slow { "slow" } else { "fast" }, [["slow", "slow"], ["fast", "fast"]]));
        let own = Api::named(&cfg.provider.name).is_none();
        // where speech stands for the named provider: itself, or one of the two makers' own services
        let voice_now = if cfg.provider.transcribe.trim().eq_ignore_ascii_case(OPENAI) && (cfg.provider.api != Api::OpenAi || cfg.provider.transcribe_url.is_some()) {
            "openai"
        } else if cfg.provider.transcribe.trim().eq_ignore_ascii_case(DEEPSEEK) && (cfg.provider.api != Api::DeepSeek || cfg.provider.transcribe_url.is_some()) {
            "deepseek"
        } else {
            "custom"
        };
        json!({
            "use": if cfg.provider.api == Api::DeepSeek { "deepseek" } else { "gpt" },
            "gpt": account.name(),
            "registered": chatgpt::registered(),
            "voice": voice(&openai, has).map_or("", Who::name),
            "acc": {"deepseek": has.deepseek, "plan": has.plan, "api": has.api},
            "custom": {
                "on": own,
                "name": if own { cfg.provider.name.as_str() } else { "" },
                "api": cfg.provider.api.name(),
                "url": if own { cfg.provider.url.as_str() } else { "" },
                "model": if own { cfg.provider.model.as_str() } else { "" },
                "transcribe": voice_now,
                "transcribe_model": if own { cfg.provider.transcribe_model.as_deref().unwrap_or("") } else { "" },
                "transcribe_url": if own && voice_now == "custom" { cfg.provider.transcribe_url.as_deref().unwrap_or("") } else { "" },
                "live": if cfg.provider.live.trim().is_empty() { "key" } else { "open" },
                "has_key": own && cfg.key(&cfg.provider.key_env).is_ok(),
            },
            "lang": cfg.lang().name(),
            "rows": rows,
            "talk": {
                "mode": if now.live.is_empty() { "key" } else { "open" },
                // a ChatGPT plan does not pay for something that listens all the time
                "needs": if needs(&cfg.provider) == Who::Plan && !has.api { "api" } else { "" },
                "key": cfg.hotkeys.talk, "name": keys::pretty(&cfg.hotkeys.talk),
                "mic": mic, "mics": mics,
            },
            "prefs": {"lines": memory::lines(&self.preferences()).collect::<Vec<_>>(), "most": memory::MOST, "log": Self::memory().is_ok_and(|m| m.any())},
        })
    }

    /// What is known about the user. How long records are kept makes no difference here.
    fn memory() -> Result<Memory> {
        Memory::usual(0).context(NO_HOME)
    }

    /// The user's own preferences, one in each line.
    pub fn preferences(&self) -> String {
        Self::memory().map(|m| m.preferences()).unwrap_or_default()
    }

    /// Whoever is at work reads them again before the next step. Empty: there are none any more.
    pub fn set_preferences(&self, text: &str) -> Result<()> {
        Self::memory()?.set_preferences(text)
    }

    /// Delete what was done on the days before and today; whoever is at work forgets it, too.
    pub fn clear_history(&self) -> Result<()> {
        Self::memory()?.clear()
    }

    fn write(&self, lines: Lines) -> Result<()> {
        let path = self.0.settings();
        let mut all = read_text(&path)?;
        for (section, key, value) in lines {
            all = with_line(&all, &section, key, &value).map_err(anyhow::Error::msg)?;
        }
        write_text(&path, &all)
    }

    pub fn set(&self, id: &str, value: &str) -> Result<()> {
        if id == "gpt" && let Some(who) = Who::named(value).filter(|w| *w != Who::DeepSeek) {
            return self.write(self.switch(who));
        }
        self.write(chosen(id, value, &self.config()).with_context(|| format!("{id} = {value}"))?)
    }

    /// Use this account. What was only right for the plan does not stay behind.
    fn switch(&self, who: Who) -> Lines {
        let mut l = use_it(who);
        if who == Who::Api && self.config().named(OPENAI).is_ok_and(|p| needs(&p) == Who::Plan) {
            l.extend(hear_with(who));
        }
        l
    }

    /// Everything as it was delivered, but whoever is connected stays, and so do who is used and the language.
    pub fn reset(&self) -> Result<()> {
        let cfg = self.config();
        self.0.restore()?;
        let mut l = use_it(needs(&cfg.provider));
        l.push(("app".into(), "language", text(cfg.app.language.name())));
        self.write(l)
    }

    /// Try the key, keep it, and use it. `to`: "voice", only to hear the user, "open", the same, and all the time. The error is for the page.
    pub async fn connect(&self, who: Who, key: &str, to: &str) -> Result<(), String> {
        let p = self.config().named(who.api().name())?;
        let sane = Key::from(&p.key_env, key).map_err(|_| t(BAD_KEY.0, BAD_KEY.1))?;
        try_key(&p, &sane).await?;
        let keep = || -> Result<()> {
            Safe::usual().context(NO_HOME)?.put(&p.key_env, key)?;
            self.write(match to {
                "voice" => hear_with(who),
                "open" => [hear_with(who), talk(true, &self.config())].concat(),
                _ => self.switch(who),
            })
        };
        keep().map_err(|e| format!("{e:#}"))
    }

    /// Connect a provider the user has named: keep its key, write it into the settings and use it.
    pub async fn connect_custom(&self, name: &str, api: &str, url: &str, model: &str, key: &str, transcribe: &str, transcribe_model: &str, transcribe_url: &str, live: &str, verify: bool) -> Result<(), String> {
        let name = name.trim().to_ascii_lowercase();
        let (api, url, model, key) = (api.trim(), url.trim().trim_end_matches('/'), model.trim(), key.trim());
        let api = Api::named(api).ok_or_else(|| t("协议应为 openai 或 deepseek", "Protocol must be openai or deepseek"))?;
        custom_name(&name)?;
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(t("地址应以 https:// 或 http:// 开头", "Address must start with https:// or http://").into());
        }
        if model.is_empty() {
            return Err(t("模型不能为空", "Model can’t be empty").into());
        }
        // who writes down what is said: this provider itself, or OpenAI's or DeepSeek's own service
        let (voice, official) = match transcribe.trim().to_ascii_lowercase().as_str() {
            "" | "custom" => (api.name().to_string(), None),
            "openai" => (OPENAI.to_string(), Some(Api::OpenAi)),
            "deepseek" => (DEEPSEEK.to_string(), Some(Api::DeepSeek)),
            other => return Err(format!("语音识别不支持：{other}")),
        };
        let live_on = match live.trim() {
            "" | "key" => false,
            "open" => true,
            other => return Err(format!("说话方式不支持：{other}")),
        };
        let live_value = match (live_on, api) {
            (false, _) => "",
            (true, Api::OpenAi) => GPT_LIVE,
            (true, Api::DeepSeek) => DEEPSEEK,
        };
        // official speech runs at the maker's own address, with the key of that account
        let (voice_url, voice_key_env) = match (official, api) {
            (Some(Api::OpenAi), Api::OpenAi) => (OPENAI_URL, "OPENAI_API_KEY"),
            (Some(Api::DeepSeek), Api::DeepSeek) => (DEEPSEEK_URL, "DEEPSEEK_API_KEY"),
            _ => ("", ""),
        };
        // a model/address of its own for writing speech down is for the provider's own speech service only
        let own_voice = official.is_none();
        let voice_model = if own_voice { transcribe_model.trim() } else { "" };
        let voice_url = if own_voice { transcribe_url.trim() } else { voice_url };
        let current = self.config();
        // Keep the spelling of an existing section and its key variable. Otherwise a case-only change can create a second provider and the
        // old key_env is used again; a manually configured key_env must not be replaced by a new derived name either.
        let section_name = current.provider_section(&name).unwrap_or_else(|| name.clone());
        let key_env = current.provider_key_env(&section_name).unwrap_or_else(|| custom_key_env(&name));
        // an empty key keeps the one already saved under this name, so settings can change without typing it again
        let kept = if key.is_empty() { Some(current.key(&key_env).map_err(|_| t("请先填写 API Key", "Fill in the API key first").to_string())?) } else { None };
        let fresh = if key.is_empty() { None } else { Some(Key::from(&key_env, key).map_err(|_| t(BAD_KEY.0, BAD_KEY.1))?) };
        let section = format!("provider.{section_name}");
        let lines: Lines = vec![
            (section.clone(), "api", text(api.name())),
            (section.clone(), "auth", text("api_key")),
            (section.clone(), "url", text(url)),
            (section.clone(), "model", text(model)),
            (section.clone(), "key_env", text(&key_env)),
            (section.clone(), "transcribe", text(&voice)),
            (section.clone(), "transcribe_url", text(voice_url)),
            (section.clone(), "transcribe_key_env", text(voice_key_env)),
            (section.clone(), "transcribe_model", text(voice_model)),
            (section.clone(), "live", text(live_value)),
            ("model".into(), "provider", text(&section_name)),
        ];
        let path = self.0.settings();
        let mut all = read_text(&path).map_err(|e| format!("{e:#}"))?;
        for (at, k, v) in &lines {
            all = with_line(&all, at.as_str(), *k, v.as_str())?;
        }
        // the file is only written when the program can read it back and the key is taken
        let cfg = Config::from_text(&all).map_err(|e| format!("{e:#}"))?.beside(&self.0.0);
        let p = cfg.named(&name)?;
        let has = Has::of(&cfg);
        if official == Some(Api::OpenAi) && !has.api {
            return Err(t("这个语音识别要用 OpenAI 账号：请先在账号里连接 OpenAI API Key", "This speech service uses OpenAI: connect an OpenAI API key under Account first").into());
        }
        if official == Some(Api::DeepSeek) && !has.deepseek {
            return Err(t("这个语音识别要用 DeepSeek 账号：请先在账号里连接 DeepSeek", "This speech service uses DeepSeek: connect a DeepSeek account first").into());
        }
        if verify {
            let at_work = fresh.as_ref().or(kept.as_ref()).ok_or_else(|| t("请先填写 API Key", "Fill in the API key first").to_string())?;
            try_custom(&p, at_work).await?;
        }
        if fresh.is_some() {
            Safe::usual().context(NO_HOME).map_err(|e| format!("{e:#}"))?.put(&key_env, key).map_err(|e| format!("{e:#}"))?;
        }
        write_text(&path, &all).map_err(|e| format!("{e:#}"))
    }

    /// The user has signed in with ChatGPT.
    pub fn signed_in(&self) -> Result<()> {
        self.write(use_it(Who::Plan))
    }

    pub async fn cut(&self, who: Who) -> Result<()> {
        let cfg = self.config();
        if who == Who::Plan {
            chatgpt::logout().await?;
        } else {
            let p = cfg.named(who.api().name()).map_err(|e| anyhow!(e))?;
            Safe::usual().context(NO_HOME)?.cut(&p.key_env, &cfg.env_file)?;
        }
        if needs(&cfg.provider) == who && let Some(other) = instead(who, Has::of(&cfg)) {
            self.write(self.switch(other))?;
        }
        Ok(())
    }

    /// What is left on the DeepSeek account; None: not known.
    pub async fn balance(&self) -> Option<String> {
        let cfg = self.config();
        let p = cfg.named(DEEPSEEK).ok()?;
        let r = client().ok()?.get(p.at("user/balance")).header("authorization", cfg.key(&p.key_env).ok()?.bearer()).send().await.ok()?;
        left(&serde_json::from_str(&r.text().await.ok()?).ok()?)
    }
}

const NO_HOME: &str = "USERPROFILE?";
const BAD_KEY: (&str, &str) = ("API Key 无效", "Invalid API key");
const NO_LINE: (&str, &str) = ("无法连接", "Can’t connect");

fn client() -> Result<reqwest::Client> {
    Ok(crate::proxy::client().redirect(reqwest::redirect::Policy::none()).timeout(Duration::from_secs(15)).build()?)
}

/// Asks for the list of models, which costs nothing.
async fn try_key(p: &Provider, key: &Key) -> Result<(), String> {
    let r = async { client()?.get(p.at("models")).header("authorization", key.bearer()).send().await.map_err(anyhow::Error::from) }.await;
    let r = r.map_err(|_| t(NO_LINE.0, NO_LINE.1))?;
    let status = r.status();
    judged(status, &r.text().await.unwrap_or_default())
}

/// The models a provider offers, for the settings window.
pub async fn list_models(url: &str, key: &str) -> Result<Vec<String>, String> {
    models_at(url, key, "models").await
}

/// The models a provider writes down what is said with, when it tells them apart (as magpie does under `kind=transcription`).
pub async fn list_transcribe_models(url: &str, key: &str) -> Result<Vec<String>, String> {
    models_at(url, key, "models?kind=transcription").await
}

async fn models_at(url: &str, key: &str, path: &str) -> Result<Vec<String>, String> {
    let url = url.trim().trim_end_matches('/');
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err(t("请先填写地址（以 https:// 或 http:// 开头）", "Enter an address starting with https:// or http:// first").into());
    }
    let key = key.trim();
    let mut r = client().map_err(|e| format!("{e:#}"))?.get(format!("{url}/{path}"));
    if !key.is_empty() {
        let k = Key::from("API_KEY", key).map_err(|_| t(BAD_KEY.0, BAD_KEY.1))?;
        r = r.header("authorization", k.bearer());
    }
    let r = r.send().await.map_err(|_| t(NO_LINE.0, NO_LINE.1))?;
    let status = r.status();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Err(t(BAD_KEY.0, BAD_KEY.1).into());
    }
    let body = r.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(t("无法获取模型列表", "Can’t fetch the model list").into());
    }
    let v: Value = serde_json::from_str(&body).map_err(|_| t("返回的不是模型列表", "The answer isn’t a model list"))?;
    Ok(models_of(&v))
}

/// Model names from the shapes a models answer usually has.
fn models_of(v: &Value) -> Vec<String> {
    let id = |m: &Value| m["id"].as_str().or_else(|| m["name"].as_str()).map(String::from);
    let all: Vec<String> = match v {
        Value::Array(a) => a.iter().filter_map(|m| m.as_str().map(String::from).or_else(|| id(m))).collect(),
        _ => v["data"].as_array().or_else(|| v["models"].as_array()).map(|a| a.iter().filter_map(id).collect()).unwrap_or_default(),
    };
    let mut out: Vec<String> = Vec::new();
    for m in all {
        if !m.is_empty() && !out.contains(&m) && out.len() < 500 {
            out.push(m);
        }
    }
    out
}

/// Asks a provider the user has named for its models, which costs nothing. Some have no such list: only a rejected key counts.
async fn try_custom(p: &Provider, key: &Key) -> Result<(), String> {
    let r = async { client()?.get(p.at("models")).header("authorization", key.bearer()).send().await.map_err(anyhow::Error::from) }.await;
    match r {
        Ok(r) if r.status() == StatusCode::UNAUTHORIZED => Err(t(BAD_KEY.0, BAD_KEY.1).into()),
        Ok(_) => Ok(()),
        Err(_) => Err(t(NO_LINE.0, NO_LINE.1).into()),
    }
}

fn judged(status: StatusCode, answer: &str) -> Result<(), String> {
    match status {
        s if s.is_success() => Ok(()),
        StatusCode::UNAUTHORIZED => Err(t(BAD_KEY.0, BAD_KEY.1).into()),
        StatusCode::FORBIDDEN if answer.contains("country") => Err(t("当前地区不可用", "Not available in your region").into()),
        // a key that may do some things and not others, such as asking for this list
        StatusCode::FORBIDDEN => Ok(()),
        _ => Err(t(NO_LINE.0, NO_LINE.1).into()),
    }
}

fn left(v: &Value) -> Option<String> {
    let all = v["balance_infos"].as_array()?;
    let one = |b: &Value| Some(format!("{}{}", if b["currency"] == "CNY" { "¥" } else { "$" }, b["total_balance"].as_str()?));
    let all: Vec<String> = all.iter().filter_map(one).collect();
    (!all.is_empty()).then(|| all.join("  "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Language;

    fn after(lines: Lines) -> Config {
        let folder = std::env::temp_dir().join(format!("sayhand-accounts-{}", std::process::id()));
        let a = Accounts(Home(folder.clone()));
        a.0.prepare().unwrap();
        a.write(lines).unwrap();
        let cfg = Config::load(&a.0.settings(), None, None).unwrap();
        std::fs::remove_dir_all(folder).unwrap();
        cfg
    }

    #[test]
    fn what_is_pressed_ends_up_in_the_settings() {
        let new = Config::delivered();
        let press = |all: &[(&str, &str)]| after(all.iter().flat_map(|(id, value)| chosen(id, value, &new).unwrap()).collect());
        let c = press(&[("use", "deepseek"), ("pointer", "slow"), ("lang", "en"), ("mic", "麦克风 (USB \"A\")"), ("key", "ctrl+alt")]);
        assert_eq!((c.provider.api, c.mouse.speed, c.app.language, c.lang()), (Api::DeepSeek, Speed::Slow, Language::En, Lang::En));
        assert_eq!((c.audio.microphone.as_str(), c.hotkeys.talk.as_str()), ("麦克风 (USB \"A\")", "ctrl+alt"));
        assert_eq!([press(&[]), press(&[("speed", "normal")]), press(&[("speed", "fast")])].map(|c| c.provider.tier), [FAST, STANDARD, FAST]);
        assert_eq!(needs(&after(use_it(Who::Plan)).provider), Who::Plan);
        let c = press(&[("voice", "deepseek")]);
        assert_eq!((c.provider.live.as_str(), c.provider.transcribe.as_str()), ("", "deepseek"));
        // how the user talks is the same with every model
        for who in [OPENAI, DEEPSEEK] {
            let live = |c: Config| c.named(who).unwrap().live;
            assert!(live(press(&[])).is_empty() && !live(press(&[("mode", "open")])).is_empty(), "{who}");
            assert!(live(after([chosen("mode", "open", &new).unwrap(), chosen("mode", "key", &new).unwrap()].concat())).is_empty());
        }
        let c = press(&[("mode", "open"), ("voice", "api")]);
        assert_eq!((c.provider.live.as_str(), c.provider.transcribe.as_str()), (GPT_LIVE, OPENAI));
        for (id, value) in [("voice", "plan"), ("speed", "\"\nkey = 1"), ("log.dir", "x"), ("lang", "fr"), ("key", "a"), ("key", "ctrl"), ("mode", "")] {
            assert!(chosen(id, value, &new).is_none(), "{id} {value}");
        }
    }

    #[test]
    fn the_page_gets_everything_it_shows() {
        let folder = std::env::temp_dir().join(format!("sayhand-page-{}", std::process::id()));
        let a = Accounts(Home(folder.clone()));
        a.0.prepare().unwrap();
        let mics = ["麦克风阵列 (Realtek)", "耳机"].map(String::from);
        let rows = |s: &Value| s["rows"].as_array().unwrap().iter().map(|r| r["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        let s = a.state(&mics);
        assert_eq!((rows(&s), &s["talk"]["mode"], &s["talk"]["name"]), (vec!["use".into(), "speed".into(), "pointer".into()], &json!("key"), &json!("F8")));
        a.set("mic", "realtek").unwrap();
        a.set("use", "deepseek").unwrap();
        a.set("mode", "open").unwrap();
        let s = a.state(&mics);
        assert_eq!((rows(&s).len(), &s["talk"]["mode"], &s["talk"]["mic"], &s["use"]), (2, &json!("open"), &json!(mics[0]), &json!("deepseek")), "DeepSeek has one speed");
        // as it was delivered, but for who is used and the language
        a.set("lang", "en").unwrap();
        a.set("pointer", "slow").unwrap();
        a.reset().unwrap();
        let s = a.state(&mics);
        assert_eq!((&s["use"], &s["lang"], &s["talk"]["mode"], &s["talk"]["mic"], &s["rows"][1]["value"]), (&json!("deepseek"), &json!("en"), &json!("key"), &json!(""), &json!("fast")));
        assert!(a.set("nothing", "x").is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_plan_is_heard_by_whoever_there_is() {
        let plan = || Provider { auth: AuthMode::Chatgpt, live: GPT_LIVE.into(), ..Default::default() };
        for (has, live, by) in [
            (Has { plan: true, api: true, deepseek: true }, true, OPENAI),
            (Has { plan: true, api: false, deepseek: true }, false, DEEPSEEK),
            (Has { plan: true, ..Default::default() }, false, OPENAI),
        ] {
            let mut p = plan();
            fit_to(&mut p, has);
            assert_eq!((!p.live.is_empty(), p.transcribe.as_str()), (live, by), "{has:?}");
        }
        // whoever has chosen DeepSeek keeps it, and with a key of one's own nothing is changed
        let mut p = Provider { live: String::new(), transcribe: DEEPSEEK.into(), ..plan() };
        assert_eq!(voice(&p, Has { plan: true, api: true, deepseek: true }), Some(Who::DeepSeek));
        p.auth = AuthMode::ApiKey;
        p.live = "x".into();
        fit_to(&mut p, Has::default());
        assert_eq!(p.live, "x");
    }

    #[test]
    fn another_account_takes_over() {
        let all = Has { deepseek: true, plan: true, api: true };
        assert_eq!(instead(Who::Plan, Has { plan: false, ..all }), Some(Who::Api));
        assert_eq!(instead(Who::DeepSeek, Has { deepseek: true, ..Default::default() }), None);
        assert_eq!(instead(Who::Api, Has { deepseek: true, ..Default::default() }), Some(Who::DeepSeek));
    }

    #[test]
    fn model_lists_are_read_in_their_usual_shapes() {
        assert_eq!(models_of(&json!({"data": [{"id": "gpt-4o"}, {"id": "deepseek-chat"}, {"id": "gpt-4o"}]})), ["gpt-4o", "deepseek-chat"]);
        assert_eq!(models_of(&json!({"models": [{"name": "llama3"}, {"id": "qwen"}]})), ["llama3", "qwen"]);
        assert_eq!(models_of(&json!(["a", {"id": "b"}])), ["a", "b"]);
        assert!(models_of(&json!({"error": "x"})).is_empty());
    }

    #[test]
    fn custom_names_and_their_keys() {
        assert_eq!(custom_key_env("my-api_1"), "SAYHAND_MY_API_1_API_KEY");
        assert_eq!(custom_key_env("MyApi"), custom_key_env("myapi"));
        let c = Config::from_text("[provider.MyApi]\napi = \"openai\"\nurl = \"https://example.com/v1\"\nkey_env = \"MY_API_KEY\"\nmodel = \"chat\"\ntranscribe = \"openai\"\n[model]\nprovider = \"myapi\"\n").unwrap();
        assert_eq!(c.provider_section("myapi").as_deref(), Some("MyApi"));
        assert_eq!(c.provider_key_env("myapi").as_deref(), Some("MY_API_KEY"));
        assert!(custom_name("myapi").is_ok() && custom_name("my-api_1").is_ok());
        for bad in ["", "openai", "DeepSeek", "live", "my.api", "我的", "a/b"] {
            assert!(custom_name(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn answers_are_understood() {
        assert!(judged(StatusCode::OK, "").is_ok() && judged(StatusCode::FORBIDDEN, "missing scopes").is_ok());
        assert_eq!(judged(StatusCode::UNAUTHORIZED, "").unwrap_err(), "API Key 无效");
        assert_eq!(judged(StatusCode::FORBIDDEN, "unsupported_country_region_territory").unwrap_err(), "当前地区不可用");
        assert_eq!(judged(StatusCode::BAD_GATEWAY, "").unwrap_err(), "无法连接");
        let v = json!({"is_available": true, "balance_infos": [{"currency": "CNY", "total_balance": "23.60"}]});
        assert_eq!(left(&v).as_deref(), Some("¥23.60"));
        assert_eq!(left(&json!({"error": 1})), None);
    }
}
