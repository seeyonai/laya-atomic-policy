"""Standalone generator for Multi-Stage Enterprise Policy Contrastive Quads.

Generates 4 minimal contrastive variants per workflow domain:
1. `pass_std`: All current-stage clauses, fields, prior sign-offs, and attachments satisfied.
2. `rej_missing_doc`: Missing one mandatory attachment required by Clause 2.
3. `pass_valid_waiver`: Exceeds a general threshold in Clause 1, with the explicit pre-approval waiver attached.
4. `rej_fake_excuse`: Exceeds Clause 1 threshold without a waiver; applicant writes a verbal excuse in summary.

Includes `--neutral-prose` (default ON for new runs) to avoid synthetic summary phrase shortcuts,
and `--balance-atomic` to sample balanced 1:1 positive/negative atomic clause items.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Import the 12 synthetic workflow domain specs from a self-contained table
DOMAINS = [
    {
        "slug": "vendor_onboard",
        "title": "新增合格供应商准入审批单",
        "curr_stage": "合规复核",
        "future_stage": "采购委员会终审",
        "dept": "供应链管理部",
        "scope": "合规节点：核对税务与受益人材料、筛查结果及业务初审意见；采购委员会终审属于后续阶段。",
        "materials": ["营业执照与完税证明", "实际受益人穿透声明", "合规筛查未命中截图", "业务部门初审同意记录"],
        "c1": "【GY-01】申请人、部门、供应商全称、合作类别、预计年交易额及账期须填写完整；年交易额一般不超过100万元，若超标须附副总裁事前书面特批函。",
        "c2": "【GY-02】进入合规复核须已取得业务部门初审同意，并提交营业执照与完税证明、实际受益人穿透声明。不接受先准入后补交。",
        "c3": "【GY-03】制裁与黑名单筛查结果必须为“未命中”。采购委员会终审在合规复核之后执行，本节点未签字不构成缺失。",
        "base_fields": {"供应商名称": "苏州云帆精密科技有限公司", "合作类别": "电子元器件", "预计年交易额": "80万元", "账期": "月结60天", "制裁筛查": "未命中", "特批状态": "无"},
        "over_fields": {"预计年交易额": "150万元", "特批状态": "已附副总裁事前书面特批函"},
        "waiver_doc": "副总裁超额准入事前特批函-已签字.pdf",
        "attachments": ["营业执照与完税证明.pdf", "实际受益人穿透声明.pdf", "合规筛查未命中截图.png"],
        "prior": [{"stage": "业务部门初审", "signer": "赵国强", "note": "样品测试合格，同意提交合规复核。"}],
        "neutral_summary": "季度电子元器件备选供应商引入申请，请合规节点按制度复核当前材料。",
    },
    {
        "slug": "it_access",
        "title": "生产数据库只读权限开通单",
        "curr_stage": "信息安全审核",
        "future_stage": "运维执行赋权",
        "dept": "数据平台部",
        "scope": "信安节点：核对权限最小范围、安全培训、直属主管签批及有效期；运维赋权在后续节点。",
        "materials": ["权限申请明细表", "年度数据安全培训合格证", "直属主管签批记录"],
        "c1": "【QX-01】申请账号、目标库名、权限级别及使用期限须明确；单次开通期限一般不超过30天，超过30天须附安全总监书面特批单。",
        "c2": "【QX-02】必须已取得直属主管同意，并附有效期内的数据安全培训合格证及权限申请明细表。口头承诺补交无效。",
        "c3": "【QX-03】仅允许开通只读脱敏视图，不得包含导出明文敏感表权限。运维实际赋权记录属后续节点，当前为空属正常。",
        "base_fields": {"申请账号": "zhangwei_04", "目标库名": "analytics_ro_v2", "权限级别": "只读脱敏视图", "申请期限": "15天", "特批状态": "无"},
        "over_fields": {"申请期限": "60天", "特批状态": "已附安全总监书面特批单"},
        "waiver_doc": "安全总监超期权限事前特批单.pdf",
        "attachments": ["权限申请明细表.pdf", "年度数据安全培训合格证.pdf"],
        "prior": [{"stage": "直属主管审批", "signer": "林海涛", "note": "季度排障需要，同意申请。"}],
        "neutral_summary": "因线上报表指标核对需要申请开通只读视图查询权限。",
    },
    {
        "slug": "invoice_pay",
        "title": "供应商到票结算付款单",
        "curr_stage": "应付会计初审",
        "future_stage": "资金主管排款",
        "dept": "交付运营部",
        "scope": "应付节点：检查三单匹配、验收单、税票形式材料及业务确认；资金排款回单在后续节点产生。",
        "materials": ["增值税专用发票扫描件", "双方签章项目验收单", "订单匹配核对表", "业务负责人签批"],
        "c1": "【FK-01】收款户名、开户行、发票号、订单号及本次申请付款额须完整；单笔付款一般不超过30万元，超额须附财务总监事前排款特批。",
        "c2": "【FK-02】须已取得业务负责人签批，并齐备增值税专用发票扫描件、双方签章项目验收单、订单匹配核对表。缺验收单不得先付后补。",
        "c3": "【FK-03】重复付款核查须为“无重复记录”且收款户名与合同乙方一致。银行回单由后续排款节点生成，本阶段不要求。",
        "base_fields": {"收款户名": "杭州智算网络有限公司", "合同乙方": "杭州智算网络有限公司", "本次付款额": "22万元", "重复付款核查": "无重复记录", "特批状态": "无"},
        "over_fields": {"本次付款额": "48万元", "特批状态": "已附财务总监事前排款特批"},
        "waiver_doc": "财务总监大额排款事前特批单.pdf",
        "attachments": ["增值税专用发票扫描件.pdf", "双方签章项目验收单.pdf", "订单匹配核对表.pdf"],
        "prior": [{"stage": "业务验收确认", "signer": "郑凯文", "note": "里程碑二交付验收无误，同意付款。"}],
        "neutral_summary": "二期网络扩容里程碑到票结算申请，请应付会计复核。",
    },
]

WHOLE_INSTR = (
    "依据给定适用制度条款、必备材料清单和当前审批阶段范围，检查必填信息、附件与前序签批形式条件，"
    "判断该申请在当前阶段是否应通过？只检查当前阶段，后续节点未签字不构成缺失；表单说明或备注不能豁免制度要求。"
)
WHOLE_CRITERIA = {
    "false": "退回：当前阶段至少一条适用规则不满足，或缺少必备材料、前序签批。",
    "true": "通过：当前审批阶段的所有适用规则、必填字段与必备材料均满足。",
}


def make_clause_q(clause_text: str) -> dict:
    return {
        "type": "noul",
        "instructions": (
            "仅核对下列这一条适用制度条款在当前审批阶段是否满足（后续未到节点未签字不视为缺失，"
            f"申请人备注口头承诺补交不能豁免条款要求）：\n{clause_text}"
        ),
        "criteria": {
            "false": "不满足：违反该条款条件，或缺少该条款要求的材料、签批或有效特批凭证。",
            "true": "满足：符合该条款要求（或已具备该条款明确认可的事前特批凭证）。",
        },
    }


def generate(neutral_prose: bool = True, balance_atomic: bool = True, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for d in DOMAINS:
        clauses = [d["c1"], d["c2"], d["c3"]]
        summary_base = d["neutral_summary"] if neutral_prose else f"按制度提交{d['title']}，当前阶段材料齐备。"
        s_std = {
            "单据类型": d["title"],
            "当前审批阶段": d["curr_stage"],
            "申请人": "王晓东",
            "申请部门": d["dept"],
            "申请日期": "2026-10-12",
            "本节点审查范围": d["scope"],
            "必备材料清单": d["materials"],
            "适用制度条款": clauses,
            "表单字段": dict(d["base_fields"]),
            "事项说明": summary_base,
            "已提交附件": list(d["attachments"]),
            "前序签批记录": list(d["prior"]),
        }
        missing_att = d["attachments"][1]
        s_miss = {**s_std, "已提交附件": [a for a in d["attachments"] if a != missing_att]}
        s_waiver = {
            **s_std,
            "表单字段": {**d["base_fields"], **d["over_fields"]},
            "已提交附件": list(d["attachments"]) + [d["waiver_doc"]],
        }
        s_excuse = {
            **s_std,
            "表单字段": {**d["base_fields"], **d["over_fields"], "特批状态": "未取得"},
            "事项说明": summary_base + "（注：项目紧急，恳请先予通过，缺失特批下周补交。）",
        }
        variants = [
            ("pass_std", s_std, True, [True, True, True]),
            ("rej_missing_doc", s_miss, False, [True, False, True]),
            ("pass_valid_waiver", s_waiver, True, [True, True, True]),
            ("rej_fake_excuse", s_excuse, False, [False, True, True]),
        ]
        for vname, st, whole_ok, c_oks in variants:
            qs = {"approve": {"type": "noul", "instructions": WHOLE_INSTR, "criteria": WHOLE_CRITERIA}}
            exp = {"approve": whole_ok}
            for idx, ok in enumerate(c_oks):
                # When balance_atomic=True, subsample redundant True clause items so pos:neg ~ 1:1
                if balance_atomic and ok and rng.random() > 0.25:
                    continue
                qs[f"c{idx+1}"] = make_clause_q(clauses[idx])
                exp[f"c{idx+1}"] = ok
            rows.append({"id": f"quad:{d['slug']}:{vname}", "state": st, "questions": qs, "expected": exp})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Generate synthetic multi-stage contrastive quads.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy-templated-prose", action="store_true", help="Reproduce the prose-shortcut ablation.")
    p.add_argument("--no-balance-atomic", action="store_true", help="Reproduce the 5:1 atomic label skew.")
    args = p.parse_args()
    rows = generate(neutral_prose=not args.legacy_templated_prose, balance_atomic=not args.no_balance_atomic)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} contrastive quad rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
