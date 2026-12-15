window.PORTSWITCH_STATUS = {
  "updated": "2026-12-15T15:52:10+08:00",
  "repo": "https://github.com/Xu-Zhou-SCU/PortSwitch-SR",
  "summary": "第 6 轮完成 166 次整工况交叉验证和 8 次复训。四类现有模型中，只有 ANPC 在已测轨迹上 X 零错。本轮没有替换已发布模型。",
  "models": {
    "TNPC": {
      "train": 120000,
      "test": 60000,
      "state": "running",
      "note": "5 μs。闭锁段的修复已通过开发集两折检查，其他时段仍有误判。",
      "trial": "原留出 240,000 项，误导通 4，漏导通 11。",
      "x": 99.99375,
      "s": 99.99375,
      "xErrors": 15,
      "feedbackXErrors": 15
    },
    "NPC": {
      "train": 39998,
      "test": 19999,
      "state": "running",
      "note": "10 μs。直接迁至 5 μs 后，719,982 项中误导通 228，漏导通 3,222。",
      "trial": "原留出 119,994 项，误导通 3，漏导通 8。",
      "x": 99.99083287497709,
      "s": 99.98583262496457,
      "xErrors": 11,
      "feedbackXErrors": 11,
      "transferXErrors": 3450
    },
    "ANPC": {
      "train": 8000,
      "test": 4000,
      "state": "running",
      "note": "50 μs。开发集、整组交叉验证和原留出工况均未发现 X 错误。",
      "trial": "原留出 24,000 项，误导通 0，漏导通 0。",
      "x": 100.0,
      "s": 99.99583333333332,
      "xErrors": 0,
      "feedbackXErrors": 0
    },
    "VSC": {
      "train": 164985,
      "test": 65994,
      "state": "running",
      "note": "新换相候选在开发集达到零错，留出时修复 15、引入 17，已淘汰。",
      "trial": "原留出 395,964 项，误导通 26，漏导通 0。",
      "x": 99.9934337465022,
      "s": 99.90453677607056,
      "xErrors": 26,
      "feedbackXErrors": 26
    }
  },
  "steps": [
    {
      "name": "模型与原始数据",
      "state": "done",
      "note": "四类历史模型已定位，16 份输入轨迹按来源核验，原始数据保留在本地。"
    },
    {
      "name": "通用规则搜索",
      "state": "done",
      "note": "PySR、物理端口变量、布尔组合和阈值拟合共用同一入口。"
    },
    {
      "name": "多语言与符号导出",
      "state": "done",
      "note": "Python、C、C++、Fortran 已逐项比对。同步生成 JSON、CSV 和 LaTeX。"
    },
    {
      "name": "整工况留出与状态递推",
      "state": "done",
      "note": "共 779,958 个测试标签。电气历史取自记录，状态可逐步反馈。"
    },
    {
      "name": "逐工况 X 零错误",
      "state": "running",
      "note": "开发集共 1,757,898 个标签，现有四模型共错 69 项。55 项在门极变化时发生。"
    },
    {
      "name": "闭环电流与仿真耗时",
      "state": "pending",
      "note": "旧波形已核对。新版仍需接入 EMT 求解器，独立测量 RMSE 与速度。"
    }
  ],
  "servers": [
    {
      "name": "本地 CPU",
      "state": "done",
      "note": "4 进程，72 次交叉验证、8 次复训。另复核四类模型的单步和状态递推。"
    },
    {
      "name": "AMD",
      "state": "done",
      "note": "6 进程完成 36 次 PySR 搜索。试验覆盖两个随机种子、门极变化采样和新增错误惩罚。"
    },
    {
      "name": "Intel",
      "state": "done",
      "note": "6 至 8 进程完成 58 次试验。检验 TNPC 的压降比较和储能 VSC 的五折稳定性。"
    }
  ],
  "events": [
    {
      "time": "2026-12-15T15:50:00+08:00",
      "text": "复核四套已发布候选。限幅外推的 NPC、TNPC 折外预测在 Python、C、C++、Fortran 的 719,988 项输出逐项一致。"
    },
    {
      "time": "2026-12-15T15:49:00+08:00",
      "text": "TNPC 两个种子复训的开发集单步和递推 X 均错 6 项。跨工况未达标，未替换原模型。"
    },
    {
      "time": "2026-12-15T15:46:00+08:00",
      "text": "储能 VSC 换相候选冻结后，原留出工况 X 从 26 错增至 28 错。S 虽减少 13 错，候选仍淘汰。"
    },
    {
      "time": "2026-12-15T15:44:00+08:00",
      "text": "TNPC 两折布尔搜索中，闭锁段修复 39,877 项，新增 0 项，其他时段仍错 2,491 项。"
    },
    {
      "time": "2026-12-15T15:40:00+08:00",
      "text": "将 X 逐标签零错误设为硬性要求。开发集和留出工况分开计数，未测项不计通过。"
    },
    {
      "time": "2026-12-15T15:11:00+08:00",
      "text": "第 5 轮通过 18 项测试，四种语言在 359,994 个开关标签上输出一致。"
    },
    {
      "time": "2026-12-15T15:10:00+08:00",
      "text": "重复回放原留出工况，TNPC 路径错误由 292 降至 15，NPC 由 380 降至 17。"
    },
    {
      "time": "2026-12-15T15:09:00+08:00",
      "text": "NPC 从 10 μs 移至 5 μs 后，路径错误由 5,009 降至 3,905。纠正 1,184 项，新增 80 项。"
    },
    {
      "time": "2026-12-15T15:08:00+08:00",
      "text": "历史 TNPC 记录存在工况行序问题。已复核旧版和修正版，尚未锁定论文独立测试划分。"
    },
    {
      "time": "2026-12-15T11:18:00+08:00",
      "text": "新增任意开关组数的 CSV 接口。14 项测试通过。"
    },
    {
      "time": "2026-12-15T11:16:00+08:00",
      "text": "完成 NPC 从 10 μs 到 5 μs 的跨步长回放，719,982 个标签中 S 错 5,009 个。"
    },
    {
      "time": "2026-12-15T11:15:00+08:00",
      "text": "研究预览版已在 GitHub 公开，自动测试和网页部署通过。"
    },
    {
      "time": "2026-12-15T11:12:00+08:00",
      "text": "TNPC 在同一开发流程中重新训练。反馈回放错误从 20,065 个降至 292 个，需全新独立工况复验。"
    },
    {
      "time": "2026-12-15T11:11:00+08:00",
      "text": "对四套生成模型完成逐标签跨语言校验，并单独记录递推误差。"
    },
    {
      "time": "2026-12-15T11:08:00+08:00",
      "text": "通过 12 项测试，覆盖严格过零、门极约束、历史重置及多语言编译。"
    },
    {
      "time": "2026-12-15T11:04:00+08:00",
      "text": "验证集改用分段连续时间窗，避免末段门极封锁掩盖误差。"
    },
    {
      "time": "2026-12-15T11:00:00+08:00",
      "text": "核对三种半桥与整机模型，分别保存历史记录与新模型。"
    },
    {
      "time": "2026-12-15T10:56:00+08:00",
      "text": "按采样步长、字段和摘要核对原始数据，测试工况整条隔离。"
    }
  ],
  "search": {
    "series": [
      {
        "id": "C-TNPC",
        "title": "TNPC · 限幅外推",
        "parallel": 4,
        "done": 8,
        "total": 8,
        "labels": 480000,
        "note": "每种方法计 480,000 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 317.0,
            "xErrors": 42368,
            "oneStepX": 42368,
            "sErrors": 44191,
            "note": "单步 X 错 42,368，修复 0，新增 0。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "限幅外推",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 501.0,
            "xErrors": 2491,
            "oneStepX": 2491,
            "sErrors": 4314,
            "note": "单步 X 错 2,491，修复 39,877，新增 0。最差单组错 1,282。 闭锁段错 0。"
          },
          {
            "name": "限幅与惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 501.0,
            "xErrors": 2491,
            "oneStepX": 2491,
            "sErrors": 4314,
            "note": "单步 X 错 2,491，修复 39,877，新增 0。最差单组错 1,282。 闭锁段错 0。"
          },
          {
            "name": "静态压降",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 432.5,
            "xErrors": 22409,
            "oneStepX": 22409,
            "sErrors": 24232,
            "note": "单步 X 错 22,409，修复 19,959，新增 0。最差单组错 21,199。 闭锁段错 19,918。"
          }
        ]
      },
      {
        "id": "D-TNPC",
        "title": "TNPC · 双种子符号搜索",
        "parallel": 6,
        "done": 12,
        "total": 12,
        "labels": 960000,
        "note": "每种方法计 960,000 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。两个种子重复计分。",
        "methods": [
          {
            "name": "基线",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 409.25,
            "xErrors": 95637,
            "oneStepX": 95637,
            "sErrors": 98460,
            "note": "单步 X 错 95,637，修复 0，新增 0。最差单组错 32,798。 闭锁段错 79,755。"
          },
          {
            "name": "限幅、门极沿与惩罚",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 545.0,
            "xErrors": 2632,
            "oneStepX": 2632,
            "sErrors": 5510,
            "note": "单步 X 错 2,632，修复 93,014，新增 9。最差单组错 1,210。 闭锁段错 0。"
          },
          {
            "name": "限幅外推",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 593.25,
            "xErrors": 15882,
            "oneStepX": 15882,
            "sErrors": 18705,
            "note": "单步 X 错 15,882，修复 79,755，新增 0。最差单组错 12,880。 闭锁段错 0。"
          }
        ]
      },
      {
        "id": "A2-NPC",
        "title": "NPC · 双种子误判惩罚",
        "parallel": 6,
        "done": 24,
        "total": 24,
        "labels": 479976,
        "note": "每种方法计 479,976 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。两个种子重复计分。",
        "methods": [
          {
            "name": "基线",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 307.0,
            "xErrors": 427,
            "oneStepX": 427,
            "sErrors": 669,
            "note": "单步 X 错 427，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "门极沿与惩罚",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 349.25,
            "xErrors": 364,
            "oneStepX": 364,
            "sErrors": 551,
            "note": "单步 X 错 364，修复 109，新增 46。最差单组错 99。"
          },
          {
            "name": "提高误判惩罚",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 340.0,
            "xErrors": 369,
            "oneStepX": 369,
            "sErrors": 609,
            "note": "单步 X 错 369，修复 104，新增 46。最差单组错 99。"
          },
          {
            "name": "最小增益 2",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 333.0,
            "xErrors": 423,
            "oneStepX": 423,
            "sErrors": 663,
            "note": "单步 X 错 423，修复 12，新增 8。最差单组错 110。"
          },
          {
            "name": "门极沿采样",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 360.75,
            "xErrors": 424,
            "oneStepX": 424,
            "sErrors": 611,
            "note": "单步 X 错 424，修复 17，新增 14。最差单组错 107。"
          },
          {
            "name": "最小增益 1",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 351.5,
            "xErrors": 429,
            "oneStepX": 429,
            "sErrors": 669,
            "note": "单步 X 错 429，修复 12，新增 14。最差单组错 110。"
          }
        ]
      },
      {
        "id": "C-NPC",
        "title": "NPC · 限幅外推",
        "parallel": 4,
        "done": 8,
        "total": 8,
        "labels": 239988,
        "note": "每种方法计 239,988 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 282.5,
            "xErrors": 216,
            "oneStepX": 216,
            "sErrors": 233,
            "note": "单步 X 错 216，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "限幅与惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 560.5,
            "xErrors": 192,
            "oneStepX": 192,
            "sErrors": 209,
            "note": "单步 X 错 192，修复 48，新增 24。最差单组错 103。"
          },
          {
            "name": "限幅外推",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 558.5,
            "xErrors": 216,
            "oneStepX": 216,
            "sErrors": 233,
            "note": "单步 X 错 216，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "静态压降",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 480.5,
            "xErrors": 216,
            "oneStepX": 216,
            "sErrors": 233,
            "note": "单步 X 错 216，修复 0，新增 0。最差单组错 113。"
          }
        ]
      },
      {
        "id": "C-ANPC",
        "title": "ANPC · 限幅外推",
        "parallel": 4,
        "done": 8,
        "total": 8,
        "labels": 48000,
        "note": "每种方法计 48,000 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "限幅外推",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "限幅与惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "静态压降",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          }
        ]
      },
      {
        "id": "B-VSC",
        "title": "储能 VSC · 五折验证",
        "parallel": 8,
        "done": 30,
        "total": 30,
        "labels": 989910,
        "note": "每种方法计 989,910 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 5,
            "total": 5,
            "state": "done",
            "nodes": 1620.8,
            "xErrors": 15,
            "oneStepX": 15,
            "sErrors": 483,
            "note": "单步 X 错 15，修复 0，新增 0。最差单组错 15。"
          },
          {
            "name": "压降与单侧阈值",
            "runs": 5,
            "total": 5,
            "state": "done",
            "nodes": 1620.8,
            "xErrors": 15,
            "oneStepX": 15,
            "sErrors": 483,
            "note": "单步 X 错 15，修复 0，新增 0。最差单组错 15。"
          },
          {
            "name": "静态压降",
            "runs": 5,
            "total": 5,
            "state": "done",
            "nodes": 1620.8,
            "xErrors": 15,
            "oneStepX": 15,
            "sErrors": 483,
            "note": "单步 X 错 15，修复 0，新增 0。最差单组错 15。"
          },
          {
            "name": "联合误判惩罚",
            "runs": 5,
            "total": 5,
            "state": "done",
            "nodes": 1620.8,
            "xErrors": 15,
            "oneStepX": 15,
            "sErrors": 483,
            "note": "单步 X 错 15，修复 0，新增 0。最差单组错 15。"
          },
          {
            "name": "增大最小支持数",
            "runs": 5,
            "total": 5,
            "state": "done",
            "nodes": 1620.8,
            "xErrors": 15,
            "oneStepX": 15,
            "sErrors": 483,
            "note": "单步 X 错 15，修复 0，新增 0。最差单组错 15。"
          },
          {
            "name": "单侧阈值",
            "runs": 5,
            "total": 5,
            "state": "done",
            "nodes": 1620.8,
            "xErrors": 15,
            "oneStepX": 15,
            "sErrors": 483,
            "note": "单步 X 错 15，修复 0，新增 0。最差单组错 15。"
          }
        ]
      },
      {
        "id": "B-TNPC",
        "title": "TNPC · 电压与区间",
        "parallel": 8,
        "done": 12,
        "total": 12,
        "labels": 480000,
        "note": "每种方法计 480,000 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 317.0,
            "xErrors": 42368,
            "oneStepX": 42368,
            "sErrors": 44191,
            "note": "单步 X 错 42,368，修复 0，新增 0。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "压降与单侧阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 432.5,
            "xErrors": 22409,
            "oneStepX": 22409,
            "sErrors": 24232,
            "note": "单步 X 错 22,409，修复 19,959，新增 0。最差单组错 21,199。 闭锁段错 19,918。"
          },
          {
            "name": "静态压降",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 432.5,
            "xErrors": 22409,
            "oneStepX": 22409,
            "sErrors": 24232,
            "note": "单步 X 错 22,409，修复 19,959，新增 0。最差单组错 21,199。 闭锁段错 19,918。"
          },
          {
            "name": "联合误判惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 432.5,
            "xErrors": 22409,
            "oneStepX": 22409,
            "sErrors": 24232,
            "note": "单步 X 错 22,409，修复 19,959，新增 0。最差单组错 21,199。 闭锁段错 19,918。"
          },
          {
            "name": "增大最小支持数",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 432.5,
            "xErrors": 22409,
            "oneStepX": 22409,
            "sErrors": 24232,
            "note": "单步 X 错 22,409，修复 19,959，新增 0。最差单组错 21,199。 闭锁段错 19,918。"
          },
          {
            "name": "单侧阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 317.0,
            "xErrors": 42368,
            "oneStepX": 42368,
            "sErrors": 44191,
            "note": "单步 X 错 42,368，修复 0，新增 0。最差单组错 21,199。 闭锁段错 39,877。"
          }
        ]
      },
      {
        "id": "B-NPC",
        "title": "NPC · 电压与区间",
        "parallel": 4,
        "done": 12,
        "total": 12,
        "labels": 239988,
        "note": "每种方法计 239,988 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 282.5,
            "xErrors": 216,
            "oneStepX": 216,
            "sErrors": 233,
            "note": "单步 X 错 216，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "联合误判惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 491.0,
            "xErrors": 194,
            "oneStepX": 194,
            "sErrors": 211,
            "note": "单步 X 错 194，修复 49，新增 27。最差单组错 105。"
          },
          {
            "name": "静态压降",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 480.5,
            "xErrors": 216,
            "oneStepX": 216,
            "sErrors": 233,
            "note": "单步 X 错 216，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "增大最小支持数",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 480.5,
            "xErrors": 216,
            "oneStepX": 216,
            "sErrors": 233,
            "note": "单步 X 错 216，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "压降与单侧阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 489.0,
            "xErrors": 218,
            "oneStepX": 218,
            "sErrors": 235,
            "note": "单步 X 错 218，修复 1，新增 3。最差单组错 113。"
          },
          {
            "name": "单侧阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 291.0,
            "xErrors": 218,
            "oneStepX": 218,
            "sErrors": 235,
            "note": "单步 X 错 218，修复 1，新增 3。最差单组错 113。"
          }
        ]
      },
      {
        "id": "B-ANPC",
        "title": "ANPC · 电压与区间",
        "parallel": 4,
        "done": 12,
        "total": 12,
        "labels": 48000,
        "note": "每种方法计 48,000 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "压降与单侧阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "静态压降",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "联合误判惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "增大最小支持数",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          },
          {
            "name": "单侧阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 74.0,
            "xErrors": 0,
            "oneStepX": 0,
            "sErrors": 33,
            "note": "单步 X 错 0，修复 0，新增 0。最差单组错 0。"
          }
        ]
      },
      {
        "id": "A-TNPC",
        "title": "TNPC · 阈值扫描",
        "parallel": 6,
        "done": 16,
        "total": 16,
        "labels": 480000,
        "note": "每种方法计 480,000 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。",
        "methods": [
          {
            "name": "基线",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 317.0,
            "xErrors": 42368,
            "oneStepX": 42368,
            "sErrors": 44191,
            "note": "单步 X 错 42,368，修复 0，新增 0。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "最小增益 2",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 317.0,
            "xErrors": 42368,
            "oneStepX": 42368,
            "sErrors": 44191,
            "note": "单步 X 错 42,368，修复 0，新增 0。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "联合搜索",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 331.5,
            "xErrors": 42369,
            "oneStepX": 42369,
            "sErrors": 44192,
            "note": "单步 X 错 42,369，修复 0，新增 1。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "差分权重",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 360.0,
            "xErrors": 42369,
            "oneStepX": 42369,
            "sErrors": 44202,
            "note": "单步 X 错 42,369，修复 3，新增 4。最差单组错 21,200。 闭锁段错 39,877。"
          },
          {
            "name": "最小增益 1",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 331.5,
            "xErrors": 42369,
            "oneStepX": 42369,
            "sErrors": 44192,
            "note": "单步 X 错 42,369，修复 0，新增 1。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "压降裕量",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 331.5,
            "xErrors": 42369,
            "oneStepX": 42369,
            "sErrors": 44192,
            "note": "单步 X 错 42,369，修复 0，新增 1。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "误判惩罚",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 331.5,
            "xErrors": 42369,
            "oneStepX": 42369,
            "sErrors": 44192,
            "note": "单步 X 错 42,369，修复 0，新增 1。最差单组错 21,199。 闭锁段错 39,877。"
          },
          {
            "name": "极性阈值",
            "runs": 2,
            "total": 2,
            "state": "done",
            "nodes": 341.0,
            "xErrors": 42465,
            "oneStepX": 42465,
            "sErrors": 44207,
            "note": "单步 X 错 42,465，修复 1，新增 98。最差单组错 21,296。 闭锁段错 39,877。"
          }
        ]
      },
      {
        "id": "A-NPC",
        "title": "NPC · 初始策略",
        "parallel": 4,
        "done": 24,
        "total": 24,
        "labels": 479976,
        "note": "每种方法计 479,976 项。表中 X、S 为状态递推错误数，修复和新增按单步与本批基线逐项对比。节点数取均值。两个种子重复计分。",
        "methods": [
          {
            "name": "基线",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 311.0,
            "xErrors": 427,
            "oneStepX": 427,
            "sErrors": 667,
            "note": "单步 X 错 427，修复 0，新增 0。最差单组错 113。"
          },
          {
            "name": "误判惩罚",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 313.0,
            "xErrors": 379,
            "oneStepX": 379,
            "sErrors": 619,
            "note": "单步 X 错 379，修复 96，新增 48。最差单组错 103。"
          },
          {
            "name": "门极沿采样",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 321.75,
            "xErrors": 422,
            "oneStepX": 422,
            "sErrors": 610,
            "note": "单步 X 错 422，修复 5，新增 0。最差单组错 108。"
          },
          {
            "name": "候选去重",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 341.25,
            "xErrors": 1938,
            "oneStepX": 1938,
            "sErrors": 2311,
            "note": "单步 X 错 1,938，修复 2，新增 1,513。最差单组错 1,609。"
          },
          {
            "name": "压降裕量",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 307.0,
            "xErrors": 4535,
            "oneStepX": 4535,
            "sErrors": 4775,
            "note": "单步 X 错 4,535，修复 298，新增 4,406。最差单组错 2,225。"
          },
          {
            "name": "联合搜索",
            "runs": 4,
            "total": 4,
            "state": "done",
            "nodes": 351.75,
            "xErrors": 4820,
            "oneStepX": 4770,
            "sErrors": 5032,
            "note": "单步 X 错 4,770，修复 277，新增 4,620。最差单组错 2,363。"
          }
        ]
      }
    ]
  }
};
