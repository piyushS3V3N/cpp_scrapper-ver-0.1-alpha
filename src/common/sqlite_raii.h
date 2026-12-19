#pragma once

#include <sqlite3.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace common {

class SqliteStmt {
public:
    SqliteStmt() = default;
    SqliteStmt(sqlite3* db, std::string_view sql) { prepare(db, sql); }
    ~SqliteStmt() { finalize(); }

    SqliteStmt(const SqliteStmt&) = delete;
    SqliteStmt& operator=(const SqliteStmt&) = delete;
    SqliteStmt(SqliteStmt&& other) noexcept : stmt_(other.stmt_) { other.stmt_ = nullptr; }
    SqliteStmt& operator=(SqliteStmt&& other) noexcept {
        if (this != &other) {
            finalize();
            stmt_ = other.stmt_;
            other.stmt_ = nullptr;
        }
        return *this;
    }

    bool prepare(sqlite3* db, std::string_view sql) {
        finalize();
        if (!db) return false;
        return sqlite3_prepare_v2(db, sql.data(), static_cast<int>(sql.size()), &stmt_, nullptr) == SQLITE_OK;
    }

    sqlite3_stmt* get() const noexcept { return stmt_; }

    void reset() noexcept {
        if (stmt_) {
            sqlite3_reset(stmt_);
            sqlite3_clear_bindings(stmt_);
        }
    }

    bool bind_text(int idx, std::string_view text) noexcept {
        if (!stmt_) return false;
        return sqlite3_bind_text(stmt_, idx, text.data(), static_cast<int>(text.size()),
                                SQLITE_TRANSIENT) == SQLITE_OK;
    }

    bool bind_int64(int idx, std::int64_t val) noexcept {
        return stmt_ && sqlite3_bind_int64(stmt_, idx, val) == SQLITE_OK;
    }

    bool bind_double(int idx, double val) noexcept {
        return stmt_ && sqlite3_bind_double(stmt_, idx, val) == SQLITE_OK;
    }

    int step() noexcept { return stmt_ ? sqlite3_step(stmt_) : SQLITE_MISUSE; }

    std::string col_text(int col) const {
        if (!stmt_) return {};
        const unsigned char* txt = sqlite3_column_text(stmt_, col);
        const int bytes = sqlite3_column_bytes(stmt_, col);
        if (!txt || bytes <= 0) return {};
        return std::string(reinterpret_cast<const char*>(txt), static_cast<std::size_t>(bytes));
    }

    std::int64_t col_int64(int col) const noexcept {
        return stmt_ ? sqlite3_column_int64(stmt_, col) : 0;
    }

    double col_double(int col) const noexcept {
        return stmt_ ? sqlite3_column_double(stmt_, col) : 0.0;
    }

private:
    void finalize() noexcept {
        if (stmt_) {
            sqlite3_finalize(stmt_);
            stmt_ = nullptr;
        }
    }

    sqlite3_stmt* stmt_ = nullptr;
};

class SqliteDb {
public:
    SqliteDb() = default;
    ~SqliteDb() { close(); }

    SqliteDb(const SqliteDb&) = delete;
    SqliteDb& operator=(const SqliteDb&) = delete;

    bool open(const std::filesystem::path& path, std::string* err = nullptr) {
        close();
        if (path != ":memory:" && path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        const int rc = sqlite3_open(path.string().c_str(), &db_);
        if (rc != SQLITE_OK) {
            if (err) *err = db_ ? sqlite3_errmsg(db_) : "sqlite3_open failed";
            close();
            return false;
        }
        sqlite3_busy_timeout(db_, 5000);
        exec("PRAGMA journal_mode=WAL;");
        return true;
    }

    void close() noexcept {
        if (db_) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
    }

    bool is_open() const noexcept { return db_ != nullptr; }
    sqlite3* get() const noexcept { return db_; }

    bool exec(const char* sql, std::string* err = nullptr) const {
        if (!db_) return false;
        char* msg = nullptr;
        const int rc = sqlite3_exec(db_, sql, nullptr, nullptr, &msg);
        if (rc != SQLITE_OK) {
            if (err && msg) *err = msg;
            if (msg) sqlite3_free(msg);
            return false;
        }
        return true;
    }

    std::int64_t last_insert_rowid() const noexcept {
        return db_ ? sqlite3_last_insert_rowid(db_) : 0;
    }

private:
    sqlite3* db_ = nullptr;
};

} // namespace common
