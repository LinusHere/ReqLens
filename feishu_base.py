"""飞书多维表格读取客户端（OpenAPI 直连，tenant_access_token）

职责：
1. 取访问令牌：应用身份（app_id/app_secret → tenant_access_token）或用户身份（user_access_token）。
2. 解析 wiki 节点 token → base_token（已给 FEISHU_BASE_TOKEN 时跳过，可完全避开 wiki 授权）。
3. 自动发现承载「需求编号」字段的表。
4. 按需求编号查询记录，抽取 标题/描述 等字段，组装成原始需求文本。

身份模式：
    应用身份（推荐，无需用户授权）：FEISHU_APP_ID + FEISHU_APP_SECRET
        应用需开通 wiki:wiki:readonly（或 wiki:node:read）、bitable:app:readonly，
        并把应用添加为该多维表格的协作者。
    用户身份：FEISHU_USER_ACCESS_TOKEN
        该 token 的授权范围需含 wiki:wiki:readonly（或 wiki:node:read）+ bitable:app:readonly，
        否则会报 99991679。

配置（环境变量 或 项目根 .env）：
    FEISHU_APP_ID            应用身份必填，自建应用 app id
    FEISHU_APP_SECRET        应用身份必填，自建应用 app secret
    FEISHU_USER_ACCESS_TOKEN 用户身份 token（与上面二选一）
    FEISHU_DOMAIN            默认 https://open.feishu.cn（海外 Lark 改 https://open.larksuite.com）
    FEISHU_WIKI_TOKEN        与 FEISHU_BASE_TOKEN 二选一；wiki 链接或其 token 均可
    FEISHU_BASE_TOKEN        多维表格 app/base token（填了就不调 wiki 接口）
    FEISHU_TABLE_ID          可选，不填则自动发现
    FEISHU_FIELD_REQ_ID      默认 需求编号
    FEISHU_FIELD_TITLE       默认 需求标题
    FEISHU_FIELD_DESC        默认 需求描述
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DEFAULT_DOMAIN = "https://open.feishu.cn"

# 常见错误码 → 可执行提示
ERROR_HINTS = {
    99991679: (
        "用户身份 token 缺少授权范围。请在应用「权限管理」开通 wiki:wiki:readonly（或 wiki:node:read）"
        "与 bitable:app:readonly，发布版本后让用户重新授权；"
        "或改用应用身份（FEISHU_APP_ID/SECRET），或直接配 FEISHU_BASE_TOKEN 跳过 wiki 接口。"
    ),
    99991672: "应用身份未开通对应权限，请在开放平台「权限管理」中开通并发布版本。",
    99991663: "应用未获取该权限，请在开放平台「权限管理」中开通并发布版本。",
    91403: "当前身份对该多维表格无访问权限，请把应用/用户添加为表格协作者（可阅读）。",
    1254302: "缺少多维表格访问权限，请确认应用已被添加为该 Base 的协作者。",
}


class FeishuError(RuntimeError):
    pass


def extract_wiki_token(raw: str) -> str:
    """支持直接粘贴完整 wiki 链接，从 /wiki/<token> 中提取 token。"""
    value = (raw or "").strip()
    if "/wiki/" in value:
        value = value.split("/wiki/", 1)[1].split("?", 1)[0].split("#", 1)[0].strip("/")
    return value


class FeishuBaseClient:
    def __init__(
        self,
        app_id: str | None = None,
        app_secret: str | None = None,
        domain: str | None = None,
        wiki_token: str | None = None,
        base_token: str | None = None,
        table_id: str | None = None,
        field_req_id: str | None = None,
        field_title: str | None = None,
        field_desc: str | None = None,
    ) -> None:
        self.app_id = app_id or os.getenv("FEISHU_APP_ID")
        self.app_secret = app_secret or os.getenv("FEISHU_APP_SECRET")
        self.domain = (domain or os.getenv("FEISHU_DOMAIN") or DEFAULT_DOMAIN).rstrip("/")
        self.wiki_token = wiki_token or os.getenv("FEISHU_WIKI_TOKEN")
        self._base_token = base_token or os.getenv("FEISHU_BASE_TOKEN")
        self._table_id = table_id or os.getenv("FEISHU_TABLE_ID")
        self.field_req_id = field_req_id or os.getenv("FEISHU_FIELD_REQ_ID") or "需求编号"
        self.field_title = field_title or os.getenv("FEISHU_FIELD_TITLE") or "需求标题"
        self.field_desc = field_desc or os.getenv("FEISHU_FIELD_DESC") or "需求描述"
        # 只有显式指定（参数或环境变量）才视为用户手填，否则交给自动识别
        self._explicit = {
            "req_id": bool(field_req_id or os.getenv("FEISHU_FIELD_REQ_ID")),
            "title": bool(field_title or os.getenv("FEISHU_FIELD_TITLE")),
            "desc": bool(field_desc or os.getenv("FEISHU_FIELD_DESC")),
        }
        self._token: str | None = None
        self._token_expire = 0.0
        self._fields_ready = False

        if not self.app_id or not self.app_secret:
            raise FeishuError("缺少 FEISHU_APP_ID / FEISHU_APP_SECRET，请在 .env 中配置。")
        if not self.wiki_token and not self._base_token:
            raise FeishuError("缺少 FEISHU_WIKI_TOKEN 或 FEISHU_BASE_TOKEN，二选一即可。")

    # ---- 鉴权 ----
    def _tenant_access_token(self) -> str:
        if self._token and time.time() < self._token_expire - 60:
            return self._token
        url = f"{self.domain}/open-apis/auth/v3/tenant_access_token/internal"
        resp = requests.post(url, json={"app_id": self.app_id, "app_secret": self.app_secret}, timeout=15)
        data = self._unwrap(resp)
        self._token = data["tenant_access_token"]
        self._token_expire = time.time() + int(data.get("expire", 7200))
        return self._token

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._tenant_access_token()}", "Content-Type": "application/json; charset=utf-8"}

    @staticmethod
    def _unwrap(resp: requests.Response) -> dict[str, Any]:
        try:
            payload = resp.json()
        except ValueError as exc:
            raise FeishuError(f"飞书接口返回非 JSON（HTTP {resp.status_code}）：{resp.text[:200]}") from exc
        if payload.get("code") not in (0, None):
            raise FeishuError(f"飞书接口报错 code={payload.get('code')} msg={payload.get('msg')}")
        return payload.get("data", payload)

    # ---- 资源定位 ----
    @property
    def base_token(self) -> str:
        if not self._base_token:
            self._base_token = self._resolve_wiki()
        return self._base_token

    def _resolve_wiki(self) -> str:
        url = f"{self.domain}/open-apis/wiki/v2/spaces/get_node"
        resp = requests.get(url, params={"token": self.wiki_token}, headers=self._headers(), timeout=15)
        data = self._unwrap(resp)
        node = data.get("node") or {}
        obj_type = node.get("obj_type")
        if obj_type != "bitable":
            raise FeishuError(f"wiki 节点指向的不是多维表格（obj_type={obj_type}），请确认链接。")
        return node["obj_token"]

    @property
    def table_id(self) -> str:
        if not self._table_id:
            self._table_id = self._discover_table()
        return self._table_id

    def _list_tables(self) -> list[dict[str, Any]]:
        url = f"{self.domain}/open-apis/bitable/v1/apps/{self.base_token}/tables"
        items: list[dict[str, Any]] = []
        page_token = ""
        while True:
            params = {"page_size": 100}
            if page_token:
                params["page_token"] = page_token
            resp = requests.get(url, params=params, headers=self._headers(), timeout=15)
            data = self._unwrap(resp)
            items.extend(data.get("items", []))
            if not data.get("has_more"):
                break
            page_token = data.get("page_token", "")
        return items

    def _list_fields(self, table_id: str) -> list[dict[str, Any]]:
        url = f"{self.domain}/open-apis/bitable/v1/apps/{self.base_token}/tables/{table_id}/fields"
        items: list[dict[str, Any]] = []
        page_token = ""
        while True:
            params = {"page_size": 100}
            if page_token:
                params["page_token"] = page_token
            resp = requests.get(url, params=params, headers=self._headers(), timeout=15)
            data = self._unwrap(resp)
            items.extend(data.get("items", []))
            if not data.get("has_more"):
                break
            page_token = data.get("page_token", "")
        return items

    def resolve_fields(self) -> None:
        """按表头关键词自动识别 编号 / 标题 / 描述 字段，手填映射有误时自动纠正。"""
        if self._fields_ready:
            return
        names = [str(f.get("field_name", "")) for f in self._list_fields(self.table_id)]

        def pick(keywords: list[str], taken: set[str]) -> str | None:
            for kw in keywords:
                for name in names:
                    if kw in name and name not in taken:
                        return name
            return None

        if not self._explicit["req_id"] or self.field_req_id not in names:
            picked = pick(["需求编号", "编号", "需求ID", "ID"], set())
            if not picked:
                raise FeishuError(f"表中找不到需求编号字段，实际字段：{'、'.join(names)}")
            self.field_req_id = picked

        taken = {self.field_req_id}

        # 描述优先取「详细描述」类长文字段，把「需求描述」这种一句话短名留给标题
        if not self._explicit["desc"] or self.field_desc not in names:
            picked = pick(["需求详细描述", "详细描述", "需求详情", "详情", "描述", "内容", "说明"], taken)
            if picked:
                self.field_desc = picked
        taken.add(self.field_desc)

        if not self._explicit["title"] or self.field_title not in names:
            picked = pick(["需求标题", "需求名称", "标题", "名称", "主题"], taken)
            if not picked:
                picked = pick(["需求描述", "简述", "摘要"], taken)
            self.field_title = picked or ""
        self._fields_ready = True

    def _discover_table(self) -> str:
        for table in self._list_tables():
            tid = table["table_id"]
            names = {f.get("field_name") for f in self._list_fields(tid)}
            if self.field_req_id in names:
                return tid
        raise FeishuError(
            f"在 base {self.base_token} 的所有表中都没找到字段「{self.field_req_id}」。"
            "请确认 FEISHU_FIELD_REQ_ID 配置或表格结构。"
        )

    def describe(self) -> dict[str, Any]:
        """探测并返回实际生效的坐标，便于排障。"""
        self.resolve_fields()
        return {
            "base_token": self.base_token,
            "table_id": self.table_id,
            "field_req_id": self.field_req_id,
            "field_title": self.field_title,
            "field_desc": self.field_desc,
        }

    # ---- 按需求编号查询 ----
    def search_by_req_id(self, req_id: str) -> dict[str, Any] | None:
        """按编号精确查询：自动编号字段只认自增数字，故先用数字部分做 is 匹配，
        不命中再试原始展示文本，最后才回退本地扫描。"""
        self.resolve_fields()
        for value in _filter_values(req_id):
            try:
                record = self._search_by_filter(value, "is")
            except FeishuError:
                continue
            if record and _same_req_id(record, self.field_req_id, req_id):
                return record
        return self._scan_records(req_id)

    def _search_by_filter(self, req_id: str, operator: str) -> dict[str, Any] | None:
        url = f"{self.domain}/open-apis/bitable/v1/apps/{self.base_token}/tables/{self.table_id}/records/search"
        body = {
            "filter": {
                "conjunction": "and",
                "conditions": [{"field_name": self.field_req_id, "operator": operator, "value": [str(req_id)]}],
            },
            "automatic_fields": True,
        }
        resp = requests.post(url, json=body, headers=self._headers(), timeout=20)
        data = self._unwrap(resp)
        items = data.get("items", [])
        return items[0] if items else None

    def _scan_records(self, req_id: str, max_pages: int = 20) -> dict[str, Any] | None:
        """分页拉取记录并在本地比对编号，兜底自动编号 / 筛选语法不兼容的情况。"""
        url = f"{self.domain}/open-apis/bitable/v1/apps/{self.base_token}/tables/{self.table_id}/records"
        target = str(req_id).strip().upper()
        partial: dict[str, Any] | None = None
        page_token = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {"page_size": 500, "automatic_fields": True}
            if page_token:
                params["page_token"] = page_token
            resp = requests.get(url, params=params, headers=self._headers(), timeout=20)
            data = self._unwrap(resp)
            for item in data.get("items", []):
                value = _cell_to_text((item.get("fields") or {}).get(self.field_req_id)).strip().upper()
                if value == target:
                    return item
                if partial is None and target and target in value:
                    partial = item
            if not data.get("has_more"):
                break
            page_token = data.get("page_token", "")
        return partial

    # ---- 列出需求编号（探测 / 排障用）----
    def list_req_ids(self, limit: int = 20) -> list[tuple[str, str]]:
        self.resolve_fields()
        url = f"{self.domain}/open-apis/bitable/v1/apps/{self.base_token}/tables/{self.table_id}/records"
        out: list[tuple[str, str]] = []
        page_token = ""
        while len(out) < limit:
            params = {"page_size": min(limit, 500)}
            if page_token:
                params["page_token"] = page_token
            resp = requests.get(url, params=params, headers=self._headers(), timeout=20)
            data = self._unwrap(resp)
            for item in data.get("items", []):
                rid = _cell_to_text((item.get("fields") or {}).get(self.field_req_id))
                out.append((item.get("record_id", ""), rid or "(空)"))
                if len(out) >= limit:
                    break
            if not data.get("has_more"):
                break
            page_token = data.get("page_token", "")
        return out

    # ---- 组装原始需求文本 ----
    def fetch_requirement(self, req_id: str) -> str:
        record = self.search_by_req_id(req_id)
        if not record:
            raise FeishuError(f"未找到需求编号为「{req_id}」的记录。")

        fields: dict[str, Any] = record.get("fields", {})

        def cell_text(key: str) -> str:
            val = fields.get(key)
            return _cell_to_text(val)

        title = cell_text(self.field_title)
        desc = cell_text(self.field_desc)
        # 表里没有独立标题列时（如「需求描述」本身就是一句话短名），用短名做标题
        if not title and desc:
            title = desc.splitlines()[0][:40]
        # 详细描述为空时退回短名，避免把「该字段为空」丢给分析
        if not desc.strip() and title:
            desc = title

        lines = [
            "## 需求标题",
            title or req_id,
            "",
            "## 需求描述",
            desc or "（该字段为空）",
            "",
            "## 需求编号",
            str(req_id),
        ]
        # 把其余非空字段也带上，给分析提供完整上下文
        extras = []
        for k, v in fields.items():
            if k in (self.field_title, self.field_desc, self.field_req_id):
                continue
            txt = _cell_to_text(v)
            if txt.strip():
                extras.append(f"- **{k}**：{_pretty(k, txt)}")
        if extras:
            lines += ["", "## 原始记录其他字段"] + extras
        return "\n".join(lines)


def _auto_number(req_id: str) -> str | None:
    """从展示文本里取出自动编号的自增数字：REQ-0001 → 1，20261130-001 → 1。"""
    tail = str(req_id).strip().rsplit("-", 1)[-1]
    digits = re.sub(r"\D", "", tail)
    return str(int(digits)) if digits else None


def _filter_values(req_id: str) -> list[str]:
    """候选筛选值：先自增数字，再原始展示文本（去重保序）。"""
    values: list[str] = []
    for value in (_auto_number(req_id), str(req_id).strip()):
        if value and value not in values:
            values.append(value)
    return values


def _same_req_id(record: dict[str, Any], field: str, req_id: str) -> bool:
    """校验服务端返回的记录确实是目标编号，避免数字前缀误命中（如 4 命中 40）。"""
    actual = _cell_to_text((record.get("fields") or {}).get(field)).strip()
    if not actual:
        return True
    if actual.upper() == str(req_id).strip().upper():
        return True
    return _auto_number(actual) == _auto_number(req_id) and _auto_number(actual) is not None


def _pretty(key: str, text: str) -> str:
    """把日期/时间字段的毫秒时间戳转成可读日期。"""
    if ("时间" in key or "日期" in key) and text.isdigit() and len(text) == 13:
        from datetime import datetime

        return datetime.fromtimestamp(int(text) / 1000).strftime("%Y-%m-%d")
    return text


def _cell_to_text(val: Any) -> str:
    """把飞书单元格值（可能是富文本数组/纯字符串/数字/人员等）拍平成文本。"""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (int, float, bool)):
        return str(val)
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict):
                # 富文本段：{type:text, text:...} / 人员 {name:...} / 链接 {link:...}
                parts.append(item.get("text") or item.get("name") or item.get("link") or json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "".join(parts)
    if isinstance(val, dict):
        if "value" in val:  # 公式/查找引用：{"type": 2, "value": [369]}
            return _cell_to_text(val["value"])
        return val.get("text") or val.get("name") or val.get("link") or json.dumps(val, ensure_ascii=False)
    return str(val)


if __name__ == "__main__":
    import sys

    client = FeishuBaseClient()
    print("探测到的坐标：", json.dumps(client.describe(), ensure_ascii=False))
    if len(sys.argv) >= 2 and sys.argv[1] == "--list":
        print("----- 需求编号列表（前 20 条）-----")
        for rec_id, rid in client.list_req_ids(20):
            print(f"  {rec_id}\t{rid}")
    else:
        if len(sys.argv) < 2:
            print("用法: python feishu_base.py <需求编号>   或   python feishu_base.py --list")
            raise SystemExit(1)
        print("----- 原始需求文本 -----")
        print(client.fetch_requirement(sys.argv[1]))
