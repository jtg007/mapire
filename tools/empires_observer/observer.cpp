// Optional read-only PHA-D9B probe; requires external Valve SDK headers.
#include "engine/iserverplugin.h"
#include "eiface.h"
#include "engine/ICollideable.h"
#include "game/server/iplayerinfo.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

namespace {
double seconds() {
    timespec v{};
    clock_gettime(CLOCK_MONOTONIC, &v);
    return v.tv_sec + v.tv_nsec / 1e9;
}
struct Client {
    edict_t *edict = nullptr;
    unsigned id = 0;
    double last = -1;
    int team = -1, health = -1;
    bool dead = true, observer = true, connected = false;
    bool alive_seen = false;
};
class Observer final : public IServerPluginCallbacks {
    IPlayerInfoManager *players_ = nullptr;
    IVEngineServer *engine_ = nullptr;
    FILE *output_ = nullptr;
    double start_ = 0;
    double sample_interval_ = 0.25;
    double last_entity_snapshot_ = -1.0;
    bool diagnostics_ = false;
    unsigned next_id_ = 0;
    bool active_ = false;
    Client clients_[64]{}; // Bounded observer capacity, not an engine limit.
    void event(const char *name, unsigned id = 0) {
        if (!output_) return;
        std::fprintf(output_, "{\"event\":\"%s\",\"t\":%.6f,\"client\":%u}\n", name, seconds() - start_, id);
        std::fflush(output_);
    }
    bool relevant_entity(const char *classname) const {
        if (!classname) return false;
        return std::strncmp(classname, "emp_info_player_", 16) == 0
            || std::strncmp(classname, "emp_building_", 13) == 0
            || (std::strncmp(classname, "emp_", 4) == 0 && std::strstr(classname, "commander") != nullptr)
            || std::strcmp(classname, "commander_manager_imp") == 0
            || std::strcmp(classname, "commander_manager_nf") == 0
            || std::strcmp(classname, "player_manager") == 0
            || std::strcmp(classname, "worldspawn") == 0;
    }
    void entity_snapshot(const char *stage) {
        if (!diagnostics_ || !output_ || !engine_) return;
        const double now = seconds() - start_;
        if (std::strcmp(stage, "periodic") == 0 && last_entity_snapshot_ >= 0.0
            && now - last_entity_snapshot_ < 1.0) return;
        last_entity_snapshot_ = now;
        std::fprintf(output_, "{\"event\":\"entity_snapshot\",\"t\":%.6f,\"stage\":\"%s\",\"entities\":[", now, stage);
        bool first = true;
        const int count = engine_->GetEntityCount();
        for (int index = 0; index < count && index < 4096; ++index) {
            edict_t *entity = engine_->PEntityOfEntIndex(index);
            if (!entity || entity->IsFree()) continue;
            const char *classname = entity->GetClassName();
            if (!relevant_entity(classname)) continue;
            if (!first) std::fputc(',', output_);
            first = false;
            std::fprintf(output_, "{\"index\":%d,\"classname\":\"%s\"", index, classname ? classname : "");
            ICollideable *collideable = entity->GetCollideable();
            if (collideable) {
                const Vector &origin = collideable->GetCollisionOrigin();
                const Vector &mins = collideable->OBBMins();
                const Vector &maxs = collideable->OBBMaxs();
                const QAngle &angles = collideable->GetCollisionAngles();
                std::fprintf(output_, ",\"origin\":[%.6f,%.6f,%.6f],\"obb_mins\":[%.6f,%.6f,%.6f],\"obb_maxs\":[%.6f,%.6f,%.6f],\"collision_angles\":[%.6f,%.6f,%.6f],\"solid\":%d,\"solid_flags\":%d",
                    origin.x, origin.y, origin.z, mins.x, mins.y, mins.z, maxs.x, maxs.y, maxs.z,
                    angles.x, angles.y, angles.z,
                    static_cast<int>(collideable->GetSolid()), collideable->GetSolidFlags());
            } else {
                std::fputs(",\"origin\":null,\"obb_mins\":null,\"obb_maxs\":null,\"collision_angles\":null,\"solid\":null,\"solid_flags\":null", output_);
            }
            std::fputs("}", output_);
        }
        std::fputs("]}\n", output_);
        std::fflush(output_);
    }
    Client *remember(edict_t *entity) {
        if (!entity) return nullptr;
        for (auto &c : clients_) if (c.edict == entity) return &c;
        for (auto &c : clients_) if (!c.edict) {
            c = Client{}; c.edict = entity; c.id = ++next_id_;
            event("connect", c.id);
            return &c;
        }
        event("capacity_exceeded");
        return nullptr;
    }
    void forget(const edict_t *entity) {
        for (auto &c : clients_) if (c.edict == entity) {
            event("disconnect", c.id); c = Client{};
        }
    }
    void sample(Client &c) {
        if (!output_ || !players_ || !c.edict) return;
        IPlayerInfo *info = players_->GetPlayerInfo(c.edict);
        if (!info) return;
        const double now = seconds() - start_;
        const bool connected = info->IsConnected(), dead = info->IsDead(), obs = info->IsObserver();
        const int team = info->GetTeamIndex(), health = info->GetHealth();
        const bool changed = c.last < 0 || c.connected != connected || c.dead != dead || c.observer != obs || c.team != team || c.health != health;
        if (!changed && now - c.last < sample_interval_) return;
        const Vector origin = info->GetAbsOrigin();
        const bool finite = std::isfinite(origin.x) && std::isfinite(origin.y) && std::isfinite(origin.z);
        std::fprintf(output_, "{\"event\":\"sample\",\"t\":%.6f,\"client\":%u,\"connected\":%s,\"fake\":%s,\"hltv\":%s,\"team\":%d,\"dead\":%s,\"observer\":%s,\"health\":%d,\"origin\":",
            now, c.id, connected ? "true" : "false", info->IsFakeClient() ? "true" : "false", info->IsHLTV() ? "true" : "false", team, dead ? "true" : "false", obs ? "true" : "false", health);
        if (finite) std::fprintf(output_, "[%.6f,%.6f,%.6f]", origin.x, origin.y, origin.z);
        else std::fputs("null", output_);
        std::fputs("}\n", output_); std::fflush(output_);
        const bool alive = connected && info->IsFakeClient() && !info->IsHLTV() && !dead && !obs && health > 0 && finite
            && (team == 2 || team == 3);
        if (diagnostics_ && alive && !c.alive_seen) entity_snapshot("first_alive");
        c.alive_seen = c.alive_seen || alive;
        c.last = now; c.connected = connected; c.dead = dead; c.observer = obs; c.team = team; c.health = health;
    }
public:
    bool Load(CreateInterfaceFn engine_factory, CreateInterfaceFn game_factory) override {
        engine_ = static_cast<IVEngineServer *>(engine_factory(INTERFACEVERSION_VENGINESERVER, nullptr));
        players_ = static_cast<IPlayerInfoManager *>(game_factory(INTERFACEVERSION_PLAYERINFOMANAGER, nullptr));
        const char *path = std::getenv("TG_SPAWN_OBSERVER_OUTPUT");
        if (!players_ || !path || path[0] != '/') return false;
        const char *diagnostic_flag = std::getenv("TG_SPAWN_OBSERVER_DIAGNOSTICS");
        diagnostics_ = diagnostic_flag && std::strcmp(diagnostic_flag, "1") == 0;
        const char *interval = std::getenv("TG_SPAWN_OBSERVER_INTERVAL");
        if (interval) {
            char *end = nullptr;
            const double parsed = std::strtod(interval, &end);
            if (end != interval && *end == '\0' && std::isfinite(parsed) && parsed >= 0.02 && parsed <= 0.25)
                sample_interval_ = parsed;
        }
        const int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) return false;
        output_ = fdopen(fd, "w");
        if (!output_) { close(fd); return false; }
        start_ = seconds();
        std::fprintf(output_, "{\"event\":\"plugin_loaded\",\"t\":0,\"callback_interface\":\"%s\",\"player_interface\":\"%s\"}\n", INTERFACEVERSION_ISERVERPLUGINCALLBACKS, INTERFACEVERSION_PLAYERINFOMANAGER);
        std::fflush(output_); return true;
    }
    void Unload() override {
        event("plugin_unloaded");
        if (output_) std::fclose(output_);
        output_ = nullptr; players_ = nullptr;
    }
    void Pause() override { active_ = false; }
    void UnPause() override { active_ = true; }
    const char *GetPluginDescription() override { return "Terrain Generator read-only spawn observer v1"; }
    void LevelInit(const char *) override { event("level_init"); entity_snapshot("map_activation"); }
    void ServerActivate(edict_t *, int, int) override { active_ = true; event("server_activate"); entity_snapshot("observer_activation"); }
    void GameFrame(bool) override {
        if (!active_) return;
        for (auto &c : clients_) sample(c);
        entity_snapshot("periodic");
    }
    void LevelShutdown() override { active_ = false; event("level_shutdown"); }
    void ClientActive(edict_t *e) override { remember(e); entity_snapshot("bot_client_created"); }
    void ClientDisconnect(edict_t *e) override { forget(e); }
    void ClientPutInServer(edict_t *e, const char *) override { remember(e); entity_snapshot("bot_client_created"); }
    void SetCommandClient(int) override {}
    void ClientSettingsChanged(edict_t *) override {}
    PLUGIN_RESULT ClientConnect(bool *, edict_t *e, const char *, const char *, char *, int) override { remember(e); return PLUGIN_CONTINUE; }
    PLUGIN_RESULT ClientCommand(edict_t *, const CCommand &) override { return PLUGIN_CONTINUE; }
    PLUGIN_RESULT NetworkIDValidated(const char *, const char *) override { return PLUGIN_CONTINUE; }
    void OnQueryCvarValueFinished(QueryCvarCookie_t, edict_t *, EQueryCvarValueStatus, const char *, const char *) override {}
    void OnEdictAllocated(edict_t *) override {}
    void OnEdictFreed(const edict_t *e) override { forget(e); }
};
Observer observer;
}
extern "C" __attribute__((visibility("default"))) void *CreateInterface(const char *name, int *code) {
    const bool match = name && !std::strcmp(name, INTERFACEVERSION_ISERVERPLUGINCALLBACKS);
    if (code) *code = match ? 0 : 1;
    return match ? static_cast<IServerPluginCallbacks *>(&observer) : nullptr;
}
