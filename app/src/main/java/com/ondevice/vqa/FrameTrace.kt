package com.ondevice.vqa

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * FrameTrace v1：每帧一条 JSON（阶段耗时 + 资源快照），落盘 files/trace.jsonl，
 * 供 PC 端 scripts/analyze_trace.py 统计 P50/P95/P99 并对慢帧自动归因。
 *
 * 快照字段：内存(avail/low_mem/meminfo)、热状态(thermal)、电池温度/电量/充电、loadavg、
 * 自身缺页(minflt/majflt)、系统 CPU jiffies(/proc/stat)、大核频点(big_mhz, cpu4-7)。
 */
class FrameTrace(private val ctx: Context) {

    private fun readText(path: String): String? =
        runCatching { File(path).readText().trim() }.getOrNull()

    fun snapshot(): JSONObject {
        val o = JSONObject()
        runCatching {
            val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            o.put("avail_mb", mi.availMem / 1048576)
            o.put("total_mb", mi.totalMem / 1048576)
            o.put("low_mem", mi.lowMemory)
        }
        runCatching {
            if (Build.VERSION.SDK_INT >= 29) {
                val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
                o.put("thermal", pm.currentThermalStatus)
            }
        }
        runCatching {
            val b: Intent? = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            if (b != null) {
                o.put("batt_temp_c", b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0)
                val level = b.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
                val scale = b.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
                if (level >= 0 && scale > 0) o.put("batt_pct", 100.0 * level / scale)
                o.put("plugged", b.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0))
            }
        }
        readText("/proc/loadavg")?.let { la ->
            val p = la.split(" ")
            if (p.size >= 2) {
                o.put("load1", p[0].toDoubleOrNull() ?: 0.0)
                o.put("load5", p[1].toDoubleOrNull() ?: 0.0)
            }
        }
        readText("/proc/self/stat")?.let { st ->
            val idx = st.lastIndexOf(") ")
            if (idx >= 0) {
                val f = st.substring(idx + 2).split(" ")
                // f[0]=state(field3)；minflt=field10→f[7]，majflt=field12→f[9]
                if (f.size > 9) {
                    o.put("minflt", f[7].toLongOrNull() ?: 0L)
                    o.put("majflt", f[9].toLongOrNull() ?: 0L)
                }
            }
        }
        readText("/proc/stat")?.let { st ->
            val line = st.lineSequence().firstOrNull { it.startsWith("cpu ") }
            if (line != null) {
                val v = line.trim().split(Regex("\\s+")).drop(1).mapNotNull { it.toLongOrNull() }
                o.put("cpu_total", v.sum())
                o.put("cpu_idle", (v.getOrNull(3) ?: 0L) + (v.getOrNull(4) ?: 0L))
            }
        }
        readText("/proc/meminfo")?.let { mi ->
            for (k in listOf("MemAvailable", "SwapFree", "Cached")) {
                val line = mi.lineSequence().firstOrNull { it.startsWith("$k:") }
                if (line != null) {
                    val kb = line.replace(Regex("[^0-9]"), "").toLongOrNull() ?: 0L
                    o.put("${k.lowercase()}_mb", kb / 1024)
                }
            }
        }
        runCatching {
            val fr = JSONArray()
            for (c in 4..7) {
                val f = readText("/sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq")
                fr.put((f?.toLongOrNull() ?: 0L) / 1000)
            }
            o.put("big_mhz", fr)
        }
        return o
    }

    fun append(obj: JSONObject) {
        runCatching {
            val dir = ctx.getExternalFilesDir(null) ?: return
            File(dir, "trace.jsonl").appendText(obj.toString() + System.lineSeparator())
        }
    }
}
